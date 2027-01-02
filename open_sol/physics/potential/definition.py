"""Model-layer definitions of the potential physics types 'electric_currents' and 'electrostatics' (one factory:
settings, features, material vocabulary, validation) plus their selftests. Loaded lazily by the
registry (physics/potential/__init__.py must not import it)."""
import math
from dataclasses import dataclass, replace

from ...core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.mirror import feature_mirror_faces, mirror_faces
from ...core.renderer import FieldInfo
from ...core.memory_estimate import (BOOL_BYTES, FLOAT32_BYTES, FLOAT64_BYTES, MemoryEstimate, combine,
                                     diffusion_system_estimate, window_cell_count)
from ...core import time_estimate as te
from ...core.time_estimate import diffusion_time_estimate
from ...fem.diffusion import (DiffusionWords, active_dofs, coupled_repeat_teaching, cudss_back_end,
                              cudss_diffusion_estimate, diffusion_solve_method, fem_diffusion_estimate,
                              fem_time_system, gradient_load_estimates, painted_fraction, pcg_linear_solver)
from ...fem.diffusion3d import fem_diffusion_estimate_3d
from ...model.definition_helpers import (AXISYMMETRIC_SPACE_SETTINGS, AZIMUTHAL_ORDER_PARAM, CG_DIFFUSION_LINEAR_ROLE,
                                         DISCRETIZATION_PARAM,
                                         antiperiodic_wrap, axisymmetric_issues, azimuthal_order_issues,
                                         azimuthal_order_of,
                                         cg_solver_issues, conducting_fraction, conducts, cross_term_materials,
                                         element_order, evaluates_to, face_conflicts, geometry_param,
                                         held_object_conflicts, held_outline, indefinite_cross_term_issue,
                                         is_axisymmetric,
                                         linear_solver_direct, linear_solver_mixed, linear_solver_multigrid,
                                         linear_solver_precision, make_apply_inward_flux, make_point_probe,
                                         mapped_domain_issues, material_follows_state, material_follows_sweep,
                                         material_part, merged_materials,
                                         mirror_face_issues, mirror_feature_issues, on_tetrahedra, on_triangles,
                                         optional_material_param, own_mirror_face_conflicts,
                                         possible_material_names, pyroelectric_params, reports_model_checks,
                                         static_permittivity_param,
                                         validate_points_inside, validated_linear_precision, window_factor_entries)
from ...model.expressions import is_identifier
from ...model.geometry import expand_entities
from ...model.definition_diffusion_design import diffusion_design_features, diffusion_optimization_iterations
from ...model.schema import (FREE_MESH_KINDS, OPTIMIZATION_STUDY, STATIONARY_STUDY, SURFACE_KINDS, TIME_DEPENDENT_STUDY,
                             FeatureType, Issue, Param, PhysicsType, feature_path, refusal_issue)
from ...model.definition_force import FORCE_FEATURE, force_scalars_help, with_force_scalars
from ...model.definition_infinite import has_infinite_elements
from ...model.field_laws import FIELD_MAGNITUDE, field_laws
from ...model.definition_periodic import apply_periodic_conditions, closed_axes, periodic_mesh_axes
from ...model.varied_values import stays_idle
from .electrolyte import (ELECTROLYTE_MODELS, ION_CONCENTRATION_FIELDS, MAX_BOLTZMANN_EXPONENT, MAX_SPECIES_FIELDS,
                          charge_symmetric, debye_length, ionic_strength, screening_coefficient, stern_capacitance)
from .renderer import (DESIGN_DENSITY_INFO, MHD_FIELD_INFOS_3D, SPACE_CHARGE_FIELD_INFOS, THREE_D_FIELD_INFOS,
                       CurrentsRenderer, ElectrostaticsRenderer)
from .solver import (DRIVE_VOLTAGE_PREFIX, ELECTROLYTE_SCALAR_PREFIXES, EXTERIOR_SCALAR_NAMES, HELD_SCALAR_PREFIXES,
                     KINDS, NEWTON_MAX_STEP, CURRENTS_POCKELS_SCHEMA, OPTIONAL_POCKELS_SCHEMA, OPTIONAL_SEEBECK_SCHEMA,
                     POCKELS_TENSOR_ARRAYS, POCKELS_Z_ARRAYS, POTENTIAL_PROPERTY_ARRAYS, SEEBECK_ARRAY,
                     SEEBECK_COUPLING, SEEBECK_SLOT, STORED_ENERGY_SCALAR, TERMINAL_WAVEFORMS, ElectrolyteRegion,
                     HeldRegion, PotentialPhysics, TerminalWaveform, held_face_bc)
from .solver_3d import PotentialPhysics3D
from .piezoresistive import (GAUGE_FACTOR_ARRAY, OPTIONAL_PIEZORESISTIVE_SCHEMA, PI_ARRAYS, PIEZORESISTIVE_ARRAYS,
                             PIEZORESISTIVE_COUPLING, RESISTIVITY_CHANGE_SLOT,
                             piezoresistive_coupled)
from .definition_photovoltaic import (LIGHT_SLOT_DOC, PHOTOVOLTAIC_MATERIAL_PROPERTIES, drive_counts,
                                      drive_memory_items, photoconducts, photovoltaic_features, photovoltaic_issues,
                                      transferred_photoconductivity)
from .definition_pyroelectric import (PYROELECTRIC_SLOT_DOC, pyroelectric_feature, pyroelectric_issues,
                                      pyroelectric_source_count, pyroelectric_static_items)
from .photovoltaic import OPTIONAL_LIGHT_SCHEMA
from .pyroelectric import OPTIONAL_PYROELECTRIC_SCHEMA
from .solver_fem import FEMHeldRegion, FEMPotentialPhysics
from .mhd import (EMF_COUPLING as MHD_EMF_COUPLING, FEM_ELEMENT_VALUES, MOTIONAL_DRIVE_ROWS, MOTIONAL_DRIVE_SLOT,
                  motional_fem_memory_items, motional_memory_items)
from .solver_fem3d import FEMHeldRegion3D, FEMPotentialPhysics3D
from .forces import ELECTROSTATIC_FORCE_FEATURE
from .open_boundaries import antiperiodic_cut, infinite_elements_feature, open_boundary_solve_text, periodic_feature
from .definition_bem_exterior import (bem_exterior_feature, enabled_exterior, exterior_solve_text,
                                      with_exterior_build_time)
from .definition_ferroelectric import ferroelectric_refusal
from .definition_contact_layers import (SCALARS_HELP as FILM_SCALARS_HELP, apply_contact_layers,
                                        contact_layer_build_time, contact_layer_feature, contact_layer_scalar_names)
from .definition_electrode_reactions import (ELECTRODE_REACTION_FEATURE, REACTION_SETTINGS,
                                             SCALARS_HELP as REACTION_SCALARS_HELP,
                                             electrode_reaction_feature, enabled_reactions, reaction_anchors,
                                             reaction_method_words, reaction_repeat, reaction_scalar_names,
                                             reaction_time_gap)
from .definition_space_charge import (CURRENTS_SPACE_CHARGE_SCHEMA, hand_material_parts,
                                      space_charge_features)
from .definition_hall import HALL_SLOT_DOC, enabled_hall, hall_coupled, hall_features, hall_slot_memory
from .definition_shells import (SCALARS_HELP as SHELL_SCALARS_HELP, current_shell_feature, current_shell_scalar_names,
                                with_shell_build_time)
from .definition_boundary_currents import SURFACE_SUMMARY, SURFACE_TEXT
from .definition_terminals import (DRIVE_PARAM, MATRIX_FEATURES, TIME_DRIVE_TEXT, anchors, apply_drive_region,
                                   design_refusal, drive_features, drive_of, drive_param, drive_solve_text,
                                   drive_value, follow_drive, held_voltage,
                                   matrix_feature_type, target_param, terminal_memory_estimate,
                                   terminal_time_estimate, with_drive_validation,
                                   surface_gap_issues)
from .definition_unset import CURRENTS_UNSET_VALUES, ELECTROSTATICS_UNSET_VALUES
from .breakdown import (BREAKDOWN_FEATURE_TYPE, BREAKDOWN_SCALARS_HELP, with_breakdown_scalars,
                        with_breakdown_time)

CURRENTS_TYPE_NAME = 'electric_currents'
ELECTROSTATICS_TYPE_NAME = 'electrostatics'

# held features (one held region / terminal each, scalar outputs); only drive voltage anchors
# (definition_terminals.anchors), electrolytes anchor too
_ANCHOR_FEATURES = frozenset({'voltage', 'terminal'})
_ELECTROLYTE_FEATURE = 'electrolyte'
_WATER_PERMITTIVITY = 80.0          # eps_dc of water near room temperature (Debye length info)
_NEUTRALITY_TOLERANCE = 1e-6        # allowed |sum z_i c_i| / sum |z_i| c_i of an electrolyte bulk
# Window float64 arrays alive at once in one Newton iteration of a nonlinear electrolyte (state, proposal, update,
# Boltzmann charge / screening sums and their per-species temporaries, tangent drive): a run item.
_NEWTON_WINDOW_ARRAYS = 12
_IONIC_DIAGONAL_ARRAYS = 6   # the same for the tangent write of every assembly (linear model: charge, screening, drive)
_FEM_IONIC_ARRAYS = 6        # element meshes: k, k V_bulk, held mask, mean V, charge, one concentration (per element)
# ... nonlinear (electrolyte_fem.ElectrolyteNewton), per point of an element: weights, V0, rho0, k0, V - V0, and the
# temporaries of one step (charge, screening, exponent, factor, weighted)
_FEM_NEWTON_ARRAYS = 10
_FEM_NEWTON_POINTS = {TRIANGLE_MESH: 12, TETRAHEDRON_MESH: 24}   # points per quadratic element (linear: 3 / 4)
_FLOAT32_NEWTON_TOLERANCE = 1e-3   # smallest nonlinear_tolerance float32 CG meets (~1e-6 of V: 4e-5 V_T at 1 V)
_SYMMETRY_FEATURE = 'symmetry'   # core.mirror.MIRROR_FEATURES of both kinds: its outer faces are model mirror planes
# a potential boundary feature on a mirror plane another physics makes (definition_helpers.mirror_face_issues; the
# type's own symmetry faces refuse it: own_mirror_face_conflicts)
_MIRROR_FACE_CONSEQUENCE = (
    'its fields unfold even there (an insulated face). A voltage face is the odd mirror of V - V_face instead (an '
    'antisymmetric bias about the plane, exact for the Dirichlet half cell), a flux face a sheet source of twice its '
    'flux on the plane; unfolded fields and doubled integrals of this physics then do not hold')


@dataclass(frozen=True)
class _KindNames:
    """Names of one potential kind: type, label, default instance, renderer, property prefix, held quantity, flux
    feature, and the coefficient as help texts write it."""
    type_name: str
    label: str
    instance_name: str
    renderer_class: type
    property_prefix: str
    held_quantity: str
    flux_feature: str
    coefficient_text: str


_KIND_NAMES = {
    'currents': _KindNames(CURRENTS_TYPE_NAME, 'Electric Currents', 'currents', CurrentsRenderer, 'sigma_dc',
                           'current', 'current_density', 'sigma_dc'),
    'electrostatics': _KindNames(ELECTROSTATICS_TYPE_NAME, 'Electrostatics', 'electrostatics',
                                 ElectrostaticsRenderer, 'eps_dc', 'charge', 'surface_charge', 'eps0 eps_dc'),
}


# ---- settings ----
_RING_WEIGHT_TEXT = ('every conductance, face and cell volume (and object-perimeter {flux}) weighted by 2 pi r (pi r '
                     'for azimuthal_order m != 0):densities keep their units, the {quantity} of a voltage / terminal '
                     '(table result, scalar output) is that of the whole ring in {unit}{totals}; {cross}_xy is a '
                     'validation error')
_GEOMETRY_PARAMS = {
    'currents': geometry_param(
        '2D currents per unit z length (terminal currents A/m)',
        '(r, z) currents, ' + _RING_WEIGHT_TEXT.format(
            flux='current_density', quantity='current', unit='A', cross='sigma_dc',
            totals=" (the 'integral' of q_joule: total power in W)"),
        'currents are per metre of depth.',
        'Currents of voltages and terminals are those of the whole ring, in amperes.'),
    'electrostatics': geometry_param(
        '2D electrostatics per unit z length (terminal charges C/m)',
        '(r, z) electrostatics, ' + _RING_WEIGHT_TEXT.format(
            flux='surface_charge', quantity='charge', unit='C', cross='eps_dc', totals=''),
        'charges are per metre of depth.',
        'Charges of voltages and terminals are those of the whole ring, in coulombs.'),
}
_NEWTON_SCALE_TEXT = 'kB T / (e max |z_i|) (the smallest over the nonlinear electrolytes; 25.7 mV for 1:1 at 298.15 K)'
_NONLINEAR_SETTINGS = (   # damped Newton of nonlinear electrolytes (core.damped_iteration)
    Param('nonlinear_tolerance', 'float', 1e-6, label='Electrolyte iteration tolerance', unit='1', min=0.0,
          min_exclusive=True,
          help='Damped Newton of nonlinear electrolytes: converged when a step changes V by at most this times '
               f'{_NEWTON_SCALE_TEXT}. Keep it above the accuracy of the linear solver in V (pcg: tolerance times the '
               'condition number). Ignored without a nonlinear electrolyte.',
          tip='How accurately the potential of a nonlinear electrolyte is converged, as a fraction of the thermal '
              'voltage (about 26 millivolts).\n\nKeep 1e-6. Only used by electrolytes with the nonlinear model.'),
    Param('nonlinear_max_iterations', 'int', 100, label='Electrolyte iteration limit', min=1,
          help='Per solve of a nonlinear electrolyte; an unconverged loop keeps its last V and logs a warning. '
               f'Rectangular cells: steps are capped at {NEWTON_MAX_STEP:g} kB T / (e max |z_i|), so a surface or '
               f'electrode potential of P such units needs at least P / {NEWTON_MAX_STEP:g} iterations. Triangles and '
               'tetrahedra: steps grow logarithmically with the gap (about 10 iterations at P = 10, 20 at P = 40); '
               'the second half of the limit is a slower line search that converges from any start.',
          tip='Largest number of iterations for a nonlinear electrolyte; each one is a full solve. Large surface or '
              'electrode potentials need more.\n\n'
              'A loop that reaches the limit keeps its unfinished result and logs a warning.'),
    Param('nonlinear_relaxation', 'float', 1.0, label='Electrolyte iteration damping', unit='1', min=1.0 / 64.0,
          max=1.0,
          help='Fraction of each Newton update applied; on rectangular cells it halves automatically (to 1/64) while '
               'the update grows and recovers once it shrinks. 1 suits the convex Boltzmann charge; lower it only when '
               'the loop oscillates.',
          tip='Fraction of each correction that is applied, between 0 and 1.\n\nKeep 1; lower it only if the '
              'iteration does not settle.'),
)
_SETTINGS = {
    'currents': (_GEOMETRY_PARAMS['currents'], AZIMUTHAL_ORDER_PARAM, DISCRETIZATION_PARAM, *REACTION_SETTINGS),
    'electrostatics': (_GEOMETRY_PARAMS['electrostatics'], AZIMUTHAL_ORDER_PARAM, DISCRETIZATION_PARAM,
                       *_NONLINEAR_SETTINGS),
}
# FeatureType.grids: rectangular cells, triangles (FEMPotentialPhysics) and tetrahedra (FEMPotentialPhysics3D)
_FEM_GRIDS = (TENSOR_MESH, TRIANGLE_MESH, TETRAHEDRON_MESH)


# ---- material vocabulary ----
def _permittivity_property(name, label, help_text='', tip=''):
    """eps_dc or a diagonal component of it (definition_helpers.static_permittivity_param)."""
    return static_permittivity_param(name, label, POTENTIAL_PROPERTY_ARRAYS[name], help_text, tip)


def _material_property(name, label, unit, minimum=None, help_text='', tip=''):
    """Potential material property Param (default None: unset properties are never written)."""
    return optional_material_param(name, label, unit, POTENTIAL_PROPERTY_ARRAYS[name], minimum, help_text, tip)


_SIGMA_DC_HELP = (
    'Sets sigma_dc_xx, _yy and _zz (component entries override it; zz read only on 3D tetrahedra); unset = 0 = '
    'insulator: no current, the cell keeps its potential, so every conducting region needs a voltage or terminal. NOT '
    'the optical sigma_e (water: sigma_e 4.22 S/m at 1.55 um, sigma_dc 5.5e-6 S/m). Gold 4.1e7, silver 6.3e7, '
    'aluminium 3.8e7, water 5.5e-6; e.g. gold 4.1e7 / (1 + 0.0034 * (heat_T - 293.15)) (a stationary study '
    'iterates). May depend on the field strength: an expression of <physics>_E_abs (|E| [V/m], in 2D also '
    'sqrt(E_x**2 + E_y**2)), e.g. a varistor 1e-9 * (1 + (currents_E_abs / 1e5)**29), is solved inside this physics on '
    'triangle and tetrahedra meshes by a Newton iteration (default settings, no coupling loop; other fields in it stay '
    'coupled): sigma_dc x |E| must rise with |E|. electric_currents_transient solves it at the end of every time step; '
    'electric_currents_ac solves it for one sinusoid: sigma_dc is written with the instantaneous |E| as elsewhere, and '
    'the value used (and shown) is the fundamental the current of a field of peak amplitude |E| has, (4 / pi) '
    'int_0^(pi/2) sigma_dc(|E| sin t) sin^2 t dt (0.28 sigma_dc(|E|) for J ~ E^31); harmonics are neglected '
    '(electric_currents_transient has them), and in a field that turns within the period (|E| = sqrt(sum |E_k|^2) of '
    'the components) the field comes out too low, by 29 % at most. One '
    'value per element, at its root mean square |E|. Rectangular cells iterate it in the study loop, '
    'which converges for weak laws only. Insulators: the named laws hopping_factor, exponential_factor and '
    'field_grading_factor give sigma_dc over one measured value, e.g. 1e-14 * hopping_factor(currents_E_abs, heat_T, '
    'W, B, E_ref, T_ref) with the measured value 1e-14 S/m at E_ref and T_ref (function list of the expressions).')
_EPS_DC_HELP = (
    'Sets eps_dc_xx, _yy and _zz (component entries override it; zz read only in 3D models); unset = 1 (vacuum): '
    'every cell takes part, one voltage / terminal anchors everything. NOT the optical eps_r = n^2: lithium niobate '
    'eps_dc 43 (eps_a) / 28 (eps_c) vs eps_r 4.9 / 4.6; silicon 11.7 vs 12.08; silica 3.9 vs 2.085; water 80.1 vs '
    '1.73. May depend on the field strength like sigma_dc: an expression of <physics>_E_abs (|E| [V/m]), D = eps0 '
    'eps_dc E with eps_dc x |E| rising with |E|, is solved inside this physics on triangle and tetrahedra meshes; in '
    'electric_currents_transient in every time step, with the displacement current d(eps0 eps_dc E)/dt of that D; '
    'electric_currents_ac iterates it in the study loop (weak dependence only).')
_XY_HELP = ('Off-diagonal {name} ({cross} of a rotated anisotropic material); keep {name}_xy^2 < {name}_xx {name}_yy '
            '(validation error for plain numbers; on strongly graded cells clearly below: the discrete operator is '
            'positive below it times 4 r / (1 + r)^2 per axis, r = neighbour width ratio). Cross flux flows only '
            'inside 2x2 cell blocks whose xx and yy are all > 0, never through outer faces. E stays -grad V; '
            '{outputs} include {cross_part} (dV/dy, dV/dx){consequence}.')
_XY_HELP_TEXTS = {
    'currents': {'name': 'sigma_dc', 'cross': 'cross conduction', 'outputs': 'J', 'cross_part': '-sigma_dc_xy',
                 'consequence': '; q_joule includes the cross power (its integral equals V * I)'},
    'electrostatics': {'name': 'eps_dc', 'cross': 'cross polarisation', 'outputs': 'D',
                       'cross_part': '-eps0 eps_dc_xy', 'consequence': ''},
}
_SIGMA_DC_TIP = ('Electrical conductivity for steady currents; empty means an insulator.\n\n'
                 'Typical: gold 4.1e7, aluminium 3.8e7, water 5.5e-6.\n\n'
                 "Not the optical 'Electric conductivity' of the wave physics, which can differ by many orders of "
                 'magnitude.\n\nIt may depend on the electric field strength (a varistor): write it with '
                 'currents_E_abs, the field strength of a physics named currents.')
_EPS_DC_TIP = ('Relative permittivity for static fields; empty means vacuum, 1.\n\n'
               'Often far above the optical value: silica 3.9 against 2.1, water 80 against 1.7.\n\n'
               'It may depend on the electric field strength: write it with electrostatics_E_abs, the field strength '
               'of a physics named electrostatics.')
_SIGMA_DC_COMPONENT_TIP = ('Static conductivity along {axis} of a material that conducts differently along x and y. '
                           "Replaces 'Static conductivity' for this direction.")
_EPS_DC_COMPONENT_TIP = ('Static relative permittivity along {axis} of a material that responds differently along x '
                         "and y. Replaces 'Static relative permittivity' for this direction.")
_CROSS_TERM_TIP_END = '\n\nIts square must stay below the x value times the y value.'
_SEEBECK_HELP = (
    'Seebeck coefficient S, read only with a heat_currents_seebeck coupling (triangles / tetrahedra): J = sigma_dc '
    '(E - S grad T), and with currents_heat_peltier the Peltier heat flux S T J in heat. Isotropic; unset = 0. A '
    'function of heat_T gives S(T) (the stationary loop iterates; the Thomson heat follows from grad S). Bi2Te3 about '
    '+-2e-4, constantan -3.5e-5, copper +1.8e-6 (typical values: check your material).')
_SEEBECK_TIP = ('Voltage a temperature difference drives across the material, per kelvin. Only the thermoelectric '
                'couplings use it; empty means none.\n\nTypical: bismuth telluride about +-200e-6, constantan '
                '-35e-6, copper about 2e-6.')
_PI_HELP = (
    'Piezoresistive coefficient {name} of a cubic crystal in its cube axes [1/Pa], Smith\'s Voigt convention: Delta '
    'rho_xx / rho0 = pi_11 sigma_xx + pi_12 (sigma_yy + sigma_zz), Delta rho_yz / rho0 = pi_44 sigma_yz (tension > 0). '
    'Read only with a solid_currents_piezoresistive coupling from a solid on the same triangle / tetrahedron mesh '
    '(its Euler angles turn the crystal into model axes; sigma_dc must be isotropic here). Unset = 0. Literature '
    'values (Smith 1954, room temperature): p-Si 7.8 Ohm cm pi_11 6.6e-11, pi_12 -1.1e-11, pi_44 138.1e-11; n-Si '
    '11.7 Ohm cm -102.2e-11, 53.4e-11, -13.6e-11 (library silicon_p_doped / silicon_n_doped); they fall with doping '
    'and temperature. Not together with gauge_factor in one material.')
_PI_TIPS = {'pi_11': 'stress along the current', 'pi_12': 'stress across the current', 'pi_44': 'shear stress'}
_PI_TIP = ('How strongly mechanical stress changes the resistivity of a crystal such as silicon, per pascal: the '
           'part from {what}, in the axes of the crystal cube. Only the piezoresistive coupling from a solid '
           'mechanics physics uses it; empty means none.\n\nTypical for p-type silicon: {typical}.')
_PI_TYPICAL = {'pi_11': '6.6e-11', 'pi_12': '-1.1e-11', 'pi_44': '138e-11'}
_GAUGE_FACTOR_HELP = (
    'Effective gauge factor GF of an isotropic piezoresistive material: Delta rho_ij / rho0 = GF strain_ij (the tensor '
    'strain of the solid), read only with a solid_currents_piezoresistive coupling (sigma_dc isotropic here). The '
    'solve keeps the undeformed shape, so GF carries the whole resistance sensitivity: a bar strained by eps along its '
    'current changes R by GF eps (a metal foil gauge, GF about 2, is mostly geometry, 1 + 2 nu; polysilicon 20-40). '
    'Unset = 0. Not together with pi_11 / pi_12 / pi_44 in one material.')
_GAUGE_FACTOR_TIP = ('Relative resistance change per unit strain along the current, as on a strain gauge data sheet. '
                     'Only the piezoresistive coupling from a solid mechanics physics uses it; empty means none.'
                     '\n\nTypical: metal foil gauges about 2, polysilicon 20 to 40.')
_POCKELS_HELP = (
    'Isotropic Pockels coefficient: sets r_xx, r_yy and r_zz (component entries override it), read only by '
    'electrostatics_em_pockels: dn_ii = -1/2 n0_ii^3 r_ii E_k, E_k the applied component (x, y; 3D also z) '
    'chosen by its field_component; unset = 0. x-cut lithium niobate, field along the optic axis: r33 = 31e-12 on the '
    'optic-axis component, r13 = 10e-12 on the others (library lithium_niobate_x_cut); 0 for silicon and silica. A '
    "crystal entry sets pockels_r11 .. _r62 (plane 'sagittal') or pockels_r11 .. _r33 ('full') instead.")
_POCKELS_TIP = ('Strength of the electro-optic (Pockels) effect: how much a static electric field changes the '
                'refractive index. Only the Pockels coupling to a wave physics uses it; empty means no effect.\n\n'
                'Typical: lithium niobate 31e-12 along its optic axis, 10e-12 across it.')
_POCKELS_COMPONENT_TIP = ("Electro-optic coefficient for light with its electric field along {axis}, {where}. "
                          "Replaces 'Electro-optic coefficient' for this direction.")
_POCKELS_TENSOR_HELP = (
    'In-plane Pockels tensor entry r_Ik (pockels_r<I><k>) of a crystal in model axes: Delta(1/n^2)_I = r_I1 E_x + '
    'r_I2 E_y, row I = 1 xx, 2 yy, 3 zz or 6 xy (eps_xy of em_fdfd_hz: Delta eps_xy = -n0_xx^2 n0_yy^2 '
    'Delta(1/n^2)_xy; other EM types drop it, validation warns). Read only by electrostatics_em_pockels, which adds '
    '-1/2 n0_ii^3 (r_i1 E_x + r_i2 E_y) whatever its field_component, on top of r_ii E_k: set these or r / r_ii, not '
    "both (validation refuses a material with both). Usually from a {'model': 'crystal'} entry: the clamped r^S in model axes (a piezoelectric strain from "
    'elastic_waves adds its index change via acoustics_em_acousto_optic, no double counting); YZ lithium niobate '
    '(model x = crystal Z, y = -Y): r11 = r33, r12 = 0, r21 = r13, r22 = -r22, r31 = r13, r32 = r22, r61 = 0, r62 = '
    'r51. Unset = 0; setting one allocates all eight arrays.')
_POCKELS_Z_HELP = (
    'Pockels tensor entry r_I3 (pockels_r<I>3) of a crystal in model axes: the response to a static field along z, '
    'Delta(1/n^2)_I = r_I3 E_z, row I = 1 xx, 2 yy, 3 zz. Read only by electrostatics_em_pockels in 3D models, which '
    'adds -1/2 n0_ii^3 r_i3 E_z whatever its field_component; a 2D model has E_z = 0 and ignores it. '
    "z-cut lithium niobate (optic axis along z): r13, r13, r33 = 8.6e-12, 8.6e-12, 30.8e-12 (library "
    "lithium_niobate_z_cut); a {'model': 'crystal', 'plane': 'full'} entry sets it. Unset = 0; setting one allocates "
    'the three arrays (12 B per cell).')
_POCKELS_FIELD_AXES = {'1': 'x', '2': 'y', '3': 'z (3D models only)'}
_POCKELS_TENSOR_ROWS = {'1': 'x', '2': 'y', '3': 'z (out of the plane)', '6': 'x and y together (the cross term)'}
# read by electrostatics_em_pockels from the electric type that is its source (the same Param objects)
POCKELS_MATERIAL_PROPERTIES = (
    _material_property('r', 'Electro-optic coefficient', 'm/V', help_text=_POCKELS_HELP, tip=_POCKELS_TIP),
    *(_material_property(f'r_{axis}{axis}', f'Electro-optic coefficient along {axis}', 'm/V',
                         help_text=f'Overrides r for n_{axis}{axis} (light polarised along {axis}).',
                         tip=_POCKELS_COMPONENT_TIP.format(axis=axis, where=where))
      for axis, where in (('x', 'in the plane'), ('y', 'in the plane'), ('z', 'out of the plane'))),
    *(_material_property(name, f'Electro-optic tensor {name[-3:]}', 'm/V',
                         help_text=_POCKELS_Z_HELP if name in POCKELS_Z_ARRAYS else _POCKELS_TENSOR_HELP,
                         tip=f'How strongly a static field along {_POCKELS_FIELD_AXES[name[-1]]} changes the '
                             'refractive index seen by light polarised along '
                             f'{_POCKELS_TENSOR_ROWS[name[-2]]}, for a crystal. Usually filled in by a crystal '
                             'entry; empty means none.')
      for name in (*POCKELS_TENSOR_ARRAYS, *POCKELS_Z_ARRAYS)),
)
_PERMITTIVITY_PROPERTIES = (
    _permittivity_property('eps_dc', 'Static relative permittivity', _EPS_DC_HELP, tip=_EPS_DC_TIP),
    _permittivity_property('eps_dc_xx', 'Static relative permittivity along x',
                           'Overrides eps_dc for this axis.',
                           tip=_EPS_DC_COMPONENT_TIP.format(axis='x')),
    _permittivity_property('eps_dc_yy', 'Static relative permittivity along y',
                           'Overrides eps_dc for this axis.',
                           tip=_EPS_DC_COMPONENT_TIP.format(axis='y')),
    _permittivity_property('eps_dc_zz', 'Static relative permittivity along z',
                           'Overrides eps_dc for this axis (3D electrostatics, solid_mechanics_3d with '
                           'piezoelectric on; 2D ignores it).',
                           tip="Static relative permittivity along z, used only in 3D models. Replaces 'Static "
                               "relative permittivity' for this direction."),
    _material_property('eps_dc_xy', 'Static relative permittivity, cross term', '1',
                       help_text=_XY_HELP.format(**_XY_HELP_TEXTS['electrostatics']),
                       tip='Cross term of a rotated crystal. Usually empty.' + _CROSS_TERM_TIP_END),
)
_MATERIAL_PROPERTIES = {   # isotropic entries before their components (components override)
    'currents': (
        _material_property('sigma_dc', 'Static conductivity', 'S/m', 0.0, _SIGMA_DC_HELP, tip=_SIGMA_DC_TIP),
        _material_property('sigma_dc_xx', 'Static conductivity along x', 'S/m', 0.0,
                           'Overrides sigma_dc for this axis.',
                           tip=_SIGMA_DC_COMPONENT_TIP.format(axis='x')),
        _material_property('sigma_dc_yy', 'Static conductivity along y', 'S/m', 0.0,
                           'Overrides sigma_dc for this axis.',
                           tip=_SIGMA_DC_COMPONENT_TIP.format(axis='y')),
        _material_property('sigma_dc_zz', 'Static conductivity along z', 'S/m', 0.0,
                           'Overrides sigma_dc for this axis (3D tetrahedra only; 2D ignores it).',
                           tip="Static conductivity along z, used only in 3D models. Replaces 'Static conductivity' "
                               'for this direction.'),
        _material_property('sigma_dc_xy', 'Static conductivity, cross term', 'S/m',
                           help_text=_XY_HELP.format(**_XY_HELP_TEXTS['currents']),
                           tip='Cross term of a rotated conductor: current also flows sideways to the field. Usually '
                               'empty.' + _CROSS_TERM_TIP_END),
        _material_property(SEEBECK_ARRAY, 'Seebeck coefficient', 'V/K', help_text=_SEEBECK_HELP, tip=_SEEBECK_TIP),
        *(_material_property(name, f'Piezoresistive coefficient {name[-2:]}', '1/Pa',
                             help_text=_PI_HELP.format(name=name),
                             tip=_PI_TIP.format(what=_PI_TIPS[name], typical=_PI_TYPICAL[name]))
          for name in PI_ARRAYS),
        _material_property(GAUGE_FACTOR_ARRAY, 'Gauge factor', '1', help_text=_GAUGE_FACTOR_HELP,
                           tip=_GAUGE_FACTOR_TIP),
        *POCKELS_MATERIAL_PROPERTIES,
        *PHOTOVOLTAIC_MATERIAL_PROPERTIES,
        *_PERMITTIVITY_PROPERTIES,   # read by the space_charge features only
    ),
    'electrostatics': (
        *_PERMITTIVITY_PROPERTIES,
        *POCKELS_MATERIAL_PROPERTIES,
        *pyroelectric_params(),
    ),
}
MATERIAL_PROPERTIES = _MATERIAL_PROPERTIES   # public name: the harmonic type reuses these Param objects


# ---- feature texts ----
_HELD_SIGN_TEXT = (
    'positive = current (electrostatics: free charge, the outward D flux) leaving the held faces / cells into the '
    'domain (a source injected inside a terminal is subtracted). A cell held by two features counts for each (the '
    'later voltage holds it; validation warns on possible overlaps); an outer face replaced by a later feature counts '
    'only for that one. E and J / D read 0 inside held cells (ideal conductor): the surface current / charge is this '
    'result. Under a mirror plane of the model (a symmetry feature, an EM mirror face): the unfolded structure\'s, x '
    '2 per plane a held face lies on or meets, or held cells reach (the image joins the region).')
_HELD_RESULT_TEXT = {
    'currents': ("Result 'table', one row [feature, voltage, current] (units '', V, A/m; axisymmetric and 3D A) and "
                 f'the extras voltage and current: {_HELD_SIGN_TEXT}'),
    'electrostatics': ("Result 'table', one row [feature, voltage, charge] (units '', V, C/m; axisymmetric and 3D C) "
                       f'and the extras voltage and charge: {_HELD_SIGN_TEXT}'),
}
_DRIVE_TEXT = {   # the non-voltage drives (definition_terminals; details in the drive help)
    'currents': 'drive floating / current: the selection is one ideal equipotential electrode drawing no net current '
                '/ feeding current (A/m; axisymmetric and 3D A) whose potential is solved (the voltage of its result, '
                'scalar voltage_<feature>); it does not anchor the solve.',
    'electrostatics': 'drive floating / charge: the selection is one ideal conductor with net charge 0 / charge '
                      '(C/m; axisymmetric and 3D C) whose potential is solved (the voltage of its result, scalar '
                      'voltage_<feature>); it does not anchor the solve.',
}
_TERMINAL_BODY_TEXT = {
    'currents': 'A metal with its own sigma_dc is equipotential anyway: a terminal feeds current in and reads it out '
                '(its cells need no sigma_dc).',
    'electrostatics': 'Electrostatics has no conductors of its own: a terminal is the conductor (its cells need no '
                      'eps_dc) and its free charge is read out.',
}
_SOURCE_PARAM_HELP = {
    'currents': 'Volumetric current injection; 2D: density * area is the current per m of depth (axisymmetric: '
                'density * ring volume, A). Must be finite on the selected cells; non-conducting cells ignore it.',
    'electrostatics': 'rho in div(eps0 eps_dc grad V) = -rho; positive raises V. 2D: density * area is the charge '
                      'per m of depth (axisymmetric: density * ring volume, C). Must be finite on the selected '
                      'cells.',
}
_SOURCE_DESCRIPTION = {
    'currents': 'Adds density to current_source_ext on the selected cells (sources add; the coupled slot is '
                'separate); the current leaves through the voltage / terminal features.',
    'electrostatics': 'Adds density to rho_free_ext on the selected cells (sources add; the coupled slot, field '
                      'rho_free, is separate).',
}
_SLOT_DOCS = {   # coupled source slot: (unit, meaning)
    'currents': ('A/m^3', 'Field current_source, added to current_source_ext of the features; each transfer '
                          'replaces it.'),
    'electrostatics': ('C/m^3', 'Field rho_free, added to rho_free_ext of the features; each transfer replaces it.'),
}
_SEEBECK_SLOT_DOC = {SEEBECK_SLOT: ('K/m', 'grad T per element, one (d, n_elements) array, or at the element '
                                           'corners (d + 1, d, n_elements) (triangles / tetrahedra only); with the '
                                           'material seebeck it adds the Seebeck current -sigma_dc S '
                                           'grad T. Written by heat_currents_seebeck; each transfer replaces it.')}
_PIEZORESISTIVE_SLOT_DOC = {RESISTIVITY_CHANGE_SLOT: (
    '1', 'Relative resistivity change Delta rho_ij / rho0 per element, one (6, n_elements) array in Voigt order xx, '
    'yy, zz, yz, xz, xy (tensor components; triangles / tetrahedra only): sigma_dc becomes sigma (I + Delta)^-1, a '
    'full tensor, at the next assembly (re-factorised). Written by solid_currents_piezoresistive; each transfer '
    'replaces it.')}
_MOTIONAL_SLOT_DOC = {MOTIONAL_DRIVE_SLOT: (
    'V/m, T', f'One ({MOTIONAL_DRIVE_ROWS}, nx, ny) float32 array on planar 2D tensor meshes, ({MOTIONAL_DRIVE_ROWS}, '
    'n_elements) on triangles / tetrahedra: rows 0-2 the motional EMF u x B [V/m], rows 3-5 the flux density B [T]. '
    '2D: the in-plane EMF drives the potential (-div(sigma grad V) = -div(sigma u x B), J = sigma (E + u x B); '
    'triangles: as the element load below); (u x B)_z gives J_z; B gives the fields lorentz_force_x / _y = (J x B)_x '
    '/ _y. Tetrahedra: the load int sigma (u x B) . grad v, J = sigma (E + u x B), lorentz_force_x / _y / _z per '
    'element. Written by flow_currents_motional_emf (which enables it); each transfer replaces it. Planar only (not '
    'axisymmetric).')}
_PROBE_DESCRIPTION = ('Potential (V) of the cell containing the point. time_dependent: one sample per re-solve plus '
                      'one at the end (V holds in between; electrostatics with a waveform: one per step at its end '
                      'time); stationary and the frequency-domain background stage: one per fixed-point iteration, '
                      'all at t = 0.')


_PHYSICS_SUMMARIES = {
    'currents': 'Steady electric currents in conductors, driven by voltages or injected currents. Gives the potential, '
                'the current density and the resistive (Joule) heating.',
    'electrostatics': 'Static electric potential and field around electrodes and charges in insulators. Gives the '
                      'charge on each electrode.',
}
_VOLTAGE_SUMMARIES = {
    'currents': 'Holds the selected domain edges or object boundaries at a fixed voltage and reports the current '
                'through them. Every conducting region needs a voltage or a terminal.',
    'electrostatics': 'Holds the selected domain edges or object boundaries at a fixed voltage and reports their '
                      'charge. The model needs at least one voltage or terminal.',
}
_TERMINAL_SUMMARIES = {
    'currents': 'Turns the selected domains into an ideal electrode at a fixed voltage and reports the current it '
                'feeds in, per metre of depth (for the whole ring in an axisymmetric model). The electrode needs no '
                'conductivity of its own.',
    'electrostatics': 'Turns the selected domains into an ideal conductor, an electrode at a fixed voltage, and '
                      'reports its charge per metre of depth (for the whole ring in an axisymmetric model). Its '
                      'permittivity does not matter.',
}
_SOURCE_PARAM_TIPS = {
    'currents': 'Current injected per volume; it leaves through the voltages and terminals.\n\n'
                'Ignored in materials without static conductivity.',
    'electrostatics': 'Free charge per volume; positive charge raises the potential.\n\n'
                      'In a planar 2D model, charge density times area gives coulombs per metre of depth (in an '
                      'axisymmetric model, times the ring volume: coulombs).',
}
_SOURCE_SUMMARIES = {
    'currents': 'Injects current throughout the selected domains.',
    'electrostatics': 'Places a fixed charge throughout the selected domains.',
}

_ELECTROLYTE_PARAMS = (
    Param('concentrations', 'float_list', [1e-3, 1e-3], label='Ion concentrations', unit='mol/L', min=0.0,
          help='Bulk concentration c_i per species (1 mM = 1e-3), in the order of valences; the bulk must be '
               'neutral, sum z_i c_i = 0 (validation error; model_check \'warning\' runs it: the linear model then '
               'keeps its screening, the nonlinear one settles where the ion charge is 0, not at bulk_potential). '
               'Uniform over the selection.',
          tip='Concentration of each kind of ion far from any charge, in moles per litre, in the same order as the '
              "'Ion valences'.\n\nExample for 1 millimolar table salt: 1e-3, 1e-3."),
    Param('valences', 'float_list', [1.0, -1.0], label='Ion valences', unit='1',
          help='Charge number z_i per concentration, none 0: Na+ / K+ 1, Cl- -1, Ca2+ 2, SO4 2- -2 (CaCl2: 2, -1 with '
               'concentrations c, 2 c).',
          tip='Charge of each kind of ion in elementary charges: 1 for sodium, -1 for chloride, 2 for calcium.\n\n'
              'Example for calcium chloride: 2, -1, with twice as much chloride as calcium.'),
    Param('temperature', 'float', 298.15, label='Temperature', unit='K', min=0.0, min_exclusive=True,
          help='T of the Boltzmann factor kB T (screening coefficient ~ 1 / T).',
          tip='Temperature of the electrolyte.\n\nTypically 298.15 K.'),
    Param('bulk_potential', 'float', 0.0, label='Bulk potential', unit='V',
          help='V_bulk, where every species has its bulk concentration (e.g. a reference electrode); V relaxes to it '
               'away from charges and electrodes.',
          tip='Potential the electrolyte settles to away from charged surfaces and electrodes, for example that of a '
              'reference electrode.\n\nUsually 0 V.'),
    Param('model', 'choice', 'linear', label='Electrolyte model', choices=ELECTROLYTE_MODELS,
          choice_labels=(('linear', 'Linear (small potentials)'), ('nonlinear', 'Nonlinear (Poisson-Boltzmann)')),
          help='linear (Debye-Hueckel, one solve): rho_ion = -k (V - V_bulk), valid for |V - V_bulk| << kB T / (|z| '
               'e) = 25.7 mV / |z| at 298 K (beyond, it overestimates the screening charge); nonlinear '
               '(Poisson-Boltzmann, damped Newton, physics settings nonlinear_*): rho_ion = sum_i z_i e n_i exp(-z_i e '
               '(V - V_bulk) / (kB T)), for potentials of several kB T / e.',
          tip='How the ions respond to the potential.\n\n'
              '- Linear: one solve; accurate only well below 25 millivolts.\n'
              '- Nonlinear: the full Boltzmann response, solved by repeated solves; needed for larger potentials, '
              'such as charged surfaces in dilute salt.'),
)
_ELECTROLYTE_DESCRIPTION = (
    'Mobile ions screening the field: on the selected cells -div(eps0 eps_dc grad V) = rho_free + rho_ion (rho_ion: '
    'see model). k = sum_i z_i^2 e^2 n_i / (kB T) [F/m^3], n_i = 1000 N_A c_i; V decays over the Debye length '
    'lambda_D = sqrt(eps0 eps_dc / k) (water, eps_dc 80, 298.15 K: 0.307 nm / sqrt(I [mol/L]), 9.7 nm at 1 mM NaCl). '
    'nonlinear: damped Newton, one warm-started CG solve per iteration (the first is the linear solution), steps '
    f'capped at {NEWTON_MAX_STEP:g} kB T / (e max |z_i|) (iterations: summary solvers nonlinear_iterations; triangles '
    'and tetrahedra: one assembly, factorisation and solve each, see nonlinear_max_iterations); point '
    'ions without size: counter-ion concentrations above a few mol/L (|V - V_bulk| beyond ~0.2 V / |z| at 1 mM) are '
    f'unphysical, the Boltzmann exponent is clipped at {MAX_BOLTZMANN_EXPONENT:g}. Both models anchor the solve (no '
    'voltage or terminal needed). Held cells (terminals, voltage perimeters) have no ions; overlapping electrolytes '
    f'add. Fields rho_ion [C/m^3] and {ION_CONCENTRATION_FIELDS[0]} .. {ION_CONCENTRATION_FIELDS[-1]} [mol/L] = the '
    'local concentration of species k at the solved V (linear: c_k (1 - z_k e (V - V_bulk) / (kB T)), negative '
    'beyond kB T / (|z_k| e)), 0 outside electrolytes and on held cells; at most '
    f'{MAX_SPECIES_FIELDS} species (more: validation warning); output only (not in expressions). Resolve lambda_D: '
    'cells of lambda_D / 3 or finer at charged surfaces and electrodes, finer for nonlinear at high potentials (1:1 '
    'layer lambda_D / cosh(e (V - V_bulk) / (2 kB T))). Triangles and tetrahedra: rho_ion and the concentrations are '
    'element means, both models; the ion charge of the nonlinear one is integrated at the element corners (linear '
    'elements: V stays between its boundary values on meshes without obtuse angles) or at 12 / 24 inner points '
    '(quadratic), and a warning names the place where V changes by more than 1 (linear) / 2 (quadratic) thermal '
    'voltages over an element longer than the local layer. Not there: a nonlinear electrolyte with infinite_elements, '
    'with a field-dependent eps_dc or, unless its ions are symmetric (1:1) with bulk_potential 0, with an antiperiodic '
    'condition; on tetrahedra no electrolyte at all with infinite_elements (use bem_exterior).')


def _electrolyte_species(values):
    """(concentrations, valences, net charge sum z_i c_i, sum |z_i| c_i) of electrolyte values [mol/L]."""
    concentrations, valences = values['concentrations'], values['valences']
    net = sum(valence * concentration for concentration, valence in zip(concentrations, valences))
    scale = sum(abs(valence) * concentration for concentration, valence in zip(concentrations, valences))
    return concentrations, valences, net, scale


def _validate_electrolyte(vctx, physics_spec, feature_spec, values):
    """Species lists (one valence per concentration, none 0), neutral bulk, no ions at all (warning), and the ionic
    strength / Debye length (info)."""
    path = feature_path(physics_spec, feature_spec)
    concentrations, valences, net, scale = _electrolyte_species(values)
    if not concentrations or len(concentrations) != len(valences):
        return [Issue('error', path, f'an electrolyte needs one valence per concentration and at least one species, '
                                     f'got {len(concentrations)} concentrations and {len(valences)} valences')]
    if any(valence == 0.0 for valence in valences):
        return [Issue('error', path, 'electrolyte valences must be non-zero (an uncharged species does not screen)')]
    if scale == 0.0:
        if not stays_idle(vctx, feature_spec.params, ('concentrations',)):
            return []
        return [Issue('warning', path, 'every ion concentration is 0: the electrolyte neither screens nor anchors '
                                       'the solve')]
    issues = []
    if len(valences) > MAX_SPECIES_FIELDS:
        issues.append(Issue('warning', path, f'{len(valences)} ion species: only the first {MAX_SPECIES_FIELDS} have '
                                             f'a concentration field ({ION_CONCENTRATION_FIELDS[0]} .. '
                                             f'{ION_CONCENTRATION_FIELDS[-1]}); every species enters the solve'))
    if abs(net) > _NEUTRALITY_TOLERANCE * scale:
        if values['model'] == 'nonlinear':
            consequence = ('the bulk ions carry a net charge, so far from every electrode V drifts to the level where '
                           'the ion charge vanishes instead of bulk_potential (without bound when all ions have one '
                           'sign), and the reported Debye length refers to the unbalanced concentrations')
        else:
            consequence = ('the linear model uses only the screening coefficient sum z_i^2 c_i, so the net charge is '
                           'left out: V decays to bulk_potential as in a neutral salt of the same ionic strength')
        issues.append(refusal_issue(
            vctx.spec, path, f'the bulk electrolyte is not neutral: sum z_i c_i = {net:.4g} mol/L; both electrolyte '
                             'models need sum z_i c_i = 0 (e.g. CaCl2: valences 2, -1 with concentrations c, 2 c)',
            consequence))
    coefficient = screening_coefficient(concentrations, valences, values['temperature'])
    issues.append(Issue('info', path, f'ionic strength {ionic_strength(concentrations, valences):.4g} mol/L, Debye '
                                      f'length {debye_length(1.0, coefficient):.4g} m x sqrt(eps_dc) '
                                      f'({debye_length(_WATER_PERMITTIVITY, coefficient):.4g} m at eps_dc '
                                      f'{_WATER_PERMITTIVITY:g}, water): resolve it with several cells'))
    return issues


def _apply_electrolyte(ctx, solver, feature_spec, values, selection):
    """Ionic space charge (linear or nonlinear model) on the selected cells; returns the ElectrolyteRegion (ionic
    strength, bulk Debye length at the mean eps_dc of the selection)."""
    concentrations, valences, _, _ = _electrolyte_species(values)
    coefficient = screening_coefficient(concentrations, valences, values['temperature'])
    mask = ctx.domain_mask(selection.entities)
    solver.add_electrolyte(mask, concentrations, valences, values['temperature'], values['bulk_potential'],
                           values['model'])
    permittivity = solver.mean_relative_permittivity(mask)
    region = ElectrolyteRegion(feature_spec.name, ionic_strength(concentrations, valences),
                               debye_length(permittivity, coefficient))
    ctx.log('info', f"feature '{feature_spec.name}': Debye length {region.debye_length:.4g} m at the mean eps_dc "
                    f'{permittivity:.4g} of the selection, ionic strength {region.ionic_strength:.4g} mol/L')
    return solver.add_electrolyte_region(region)


def _electrolyte_anchors(vctx, feature):
    """True when an enabled electrolyte feature has valid values with a non-zero sum z_i^2 c_i."""
    if not feature.enabled or feature.type != _ELECTROLYTE_FEATURE:
        return False
    values = vctx.values(_ELECTROLYTE_PARAMS, feature.params)
    return values is not None and screening_coefficient(values['concentrations'], values['valences'], 1.0) > 0.0


def _nonlinear_electrolytes(vctx, physics_spec):
    """The enabled electrolyte features of physics_spec whose values resolve to model 'nonlinear'."""
    return [feature for feature in physics_spec.features
            if feature.enabled and feature.type == _ELECTROLYTE_FEATURE
            and (vctx.values(_ELECTROLYTE_PARAMS, feature.params) or {}).get('model') == 'nonlinear']


def _nonlinear_precision_issues(vctx, physics_spec, settings_values, path):
    """Warning: a nonlinear electrolyte with a single-precision CG and a Newton tolerance below what float32 V can
    resolve."""
    if not _nonlinear_electrolytes(vctx, physics_spec) or validated_linear_precision(vctx, physics_spec) != 'float32' \
            or settings_values['nonlinear_tolerance'] >= _FLOAT32_NEWTON_TOLERANCE:
        return []
    return [Issue('warning', path, "nonlinear electrolyte with a single-precision linear solver: each Newton step's "
                                   f'solve is accurate to ~1e-6 of V, so nonlinear_tolerance '
                                   f"{settings_values['nonlinear_tolerance']:g} may never be met; use a double or mixed "
                                   f'precision pcg node or nonlinear_tolerance >= {_FLOAT32_NEWTON_TOLERANCE:g}')]


def _electrolyte_memory_estimate(values, n_selected_cells, mesh):
    """Two bool window masks (the IonicMedium's, the union) and the temporaries of the ionic diagonal write (model
    nonlinear: of a Newton iteration) as a transient item, taken as not overlapping the physics' own refactorisation
    phase; triangles / tetrahedra: the medium's element mask and the per-element ionic loss / charge temporaries,
    nonlinear also the values at its points (quadratic elements, the upper figure: the settings are not known here)
    and the element matrices of the tangent."""
    if mesh.kind in FREE_MESH_KINDS:
        n_elements = int(mesh.n_elements)
        items = [('electrolyte element mask (bool)', BOOL_BYTES * n_elements),
                 (f'ionic terms ({_FEM_IONIC_ARRAYS} x float64 per element)',
                  _FEM_IONIC_ARRAYS * FLOAT64_BYTES * n_elements)]
        if values['model'] == 'nonlinear':
            selected = min(int(n_selected_cells), n_elements) if n_selected_cells else n_elements
            points = _FEM_NEWTON_POINTS[mesh.kind]
            n_local = 6 if mesh.kind == TRIANGLE_MESH else 10
            items += [(f'nonlinear electrolyte: values at {points} points per element ({_FEM_NEWTON_ARRAYS} x float64)',
                       _FEM_NEWTON_ARRAYS * points * FLOAT64_BYTES * selected),
                      ('nonlinear electrolyte: element matrices (float64)', n_local ** 2 * FLOAT64_BYTES * selected)]
        return MemoryEstimate.from_items(host_items=tuple(items))
    window_cells = math.prod(mesh.window_axis_cells)
    nonlinear = values['model'] == 'nonlinear'
    n_arrays = _NEWTON_WINDOW_ARRAYS if nonlinear else _IONIC_DIAGONAL_ARRAYS
    label = 'Newton iteration' if nonlinear else 'ionic diagonal'
    return MemoryEstimate.from_items((('electrolyte masks (2 x bool window)', 2 * BOOL_BYTES * window_cells),),
                                     transient_items=((label, f'{label} temporaries ({n_arrays} x float64 window)',
                                                       n_arrays * FLOAT64_BYTES * window_cells),))


def _voltage_param(kind, help_text, tip):
    return Param('voltage', 'float', 1.0, label='Voltage', unit='V', follows_parameters=True,
                 time_dependent=kind == 'currents', visible_if=((DRIVE_PARAM, ('voltage',)),),
                 help=f'{help_text} Drive voltage only. Follows reuse_build.'
                      + (TIME_DRIVE_TEXT if kind == 'currents' else ''), tip=tip)


# ---- driven terminals (electrostatics) ----
_DRIVEN = (('waveform', TERMINAL_WAVEFORMS[1:]),)
_WAVEFORM_PARAMS = (
    Param('waveform', 'choice', 'none', label='Voltage waveform', choices=TERMINAL_WAVEFORMS,
          choice_labels=(('none', 'Constant'), ('ricker', 'Ricker wavelet'), ('gaussian', 'Gaussian pulse'),
                         ('cw', 'Continuous wave')), visible_if=((DRIVE_PARAM, ('voltage',)),),
          help='V(t) = voltage s(t) (the elastic_waves source waveforms): none = constant; ricker = Ricker wavelet '
               'peaking at frequency, value 1 at t0 = 4 / frequency; gaussian = sin carrier under a gaussian envelope '
               'of relative bandwidth (t0 = 4.5 / (pi bandwidth frequency)); cw = sin(2 pi f t) ramped in by 1 - '
               'exp(-t / (3 T)), T = 1 / f, steady after ~15 periods. Exact superposition of one static solve per '
               'distinct waveform plus the constant part (redone after every operator change), written at the end '
               'time of each step, charges included. time_dependent only (stationary: s(0) ~ 0, validation warns); '
               'not with an electrolyte (validation error). A 2D interdigital transducer is two terminals with the '
               'same waveform and opposite voltages. Drive voltage only.',
          tip='How the voltage varies in time; Constant holds it.\n\n- Ricker wavelet: one short pulse.\n- Gaussian '
              'pulse: a few oscillations at the frequency.\n- Continuous wave: a steady sine.'),
    Param('frequency', 'float', 1e8, label='Frequency', unit='Hz', min=0.0, min_exclusive=True, visible_if=_DRIVEN,
          help='Centre (gaussian, cw) or peak (ricker) frequency of the waveform.',
          tip='Frequency of the voltage waveform in hertz; 1e8 is 100 MHz.'),
    Param('bandwidth', 'float', 0.5, label='Relative bandwidth', unit='1', min=0.0, min_exclusive=True,
          visible_if=(('waveform', ('gaussian',)),),
          help='Spectral width / frequency of the gaussian (amplitude spectrum 1/e at f (1 +- bandwidth)).',
          tip='Width of the pulse spectrum relative to the frequency; 0.5 is typical.'),
)


# ---- Stern layer of voltage faces (electrostatics) ----
_STERN_PARAMS = (
    Param('stern_thickness', 'float', 0.0, label='Stern layer thickness', unit='m', min=0.0,
          visible_if=((DRIVE_PARAM, ('voltage',)),),
          help='Thickness d_S of a compact (Stern / Helmholtz) layer between the electrode and the first cells; 0 = '
               'none (V on the face). > 0: a Robin face h = C_S = eps0 stern_permittivity / d_S [F/m^2], external = '
               'voltage, so V drops by sigma / C_S across it (sigma = D.n into the domain = electrode charge per area; '
               'Gouy-Chapman-Stern: voltage = psi_d + sigma / C_S). The layer is not drawn and holds no ions (the '
               'electrolyte begins at the face). Outer faces only (validation error with objects); the charge is the '
               'D flux through it. Typical 0.2 to 0.5 nm. Drive voltage only.',
          tip='Thickness of the ion-free layer between the electrode and the electrolyte; 0 means none.\n\n'
              'Typical 0.3 nanometres. Only on domain edges.'),
    Param('stern_permittivity', 'float', 10.0, label='Stern layer permittivity', unit='1', min=1.0,
          visible_if=((DRIVE_PARAM, ('voltage',)),),
          help='eps_S (oriented water: 6 to 30); only with stern_thickness > 0.',
          tip='Relative permittivity of the ion-free layer; water next to an electrode is often given 6 to 30.'),
)


def _stern_capacitance(values) -> float:
    """C_S [F/m^2] of voltage values (0 without a Stern layer or for the currents kind)."""
    return stern_capacitance(values.get('stern_thickness') or 0.0, values.get('stern_permittivity') or 1.0)


def _validate_electrostatic_voltage(vctx, physics_spec, feature_spec, values):
    """Driven waveform warning; error: a Stern layer with objects selected (outer faces only)."""
    issues = _validate_driven(vctx, physics_spec, feature_spec, values)
    if _stern_capacitance(values) > 0.0:
        try:
            objects = [name for name in expand_entities(vctx.spec, feature_spec.selection) if name in vctx.shapes]
        except (ValueError, KeyError, TypeError):   # reported by the selection checks
            objects = []
        if objects:
            issues.append(Issue('error', feature_path(physics_spec, feature_spec),
                                f"a Stern layer (stern_thickness > 0) applies to whole outer faces only, not to the objects "
                                f"{', '.join(objects)}: select the domain edges, or set stern_thickness 0"))
    return issues


def _terminal_waveform(values):
    """TerminalWaveform of voltage / terminal values, None for a constant voltage (or the currents kind)."""
    if values.get('waveform', 'none') == 'none':
        return None
    return TerminalWaveform(values['waveform'], float(values['frequency']), float(values.get('bandwidth') or 0.5))


def _validate_driven(vctx, physics_spec, feature_spec, values):
    """Warning: a waveform outside a time_dependent study (held at voltage x s(0) ~ 0 V)."""
    if values.get('waveform', 'none') == 'none' or vctx.spec.study.type == TIME_DEPENDENT_STUDY:
        return []
    return [Issue('warning', feature_path(physics_spec, feature_spec),
                  f"waveform {values['waveform']}: outside a time_dependent study the voltage is voltage x s(0), about "
                  '0 V; use waveform none for a constant voltage')]


def _is_driven(feature):
    """True for an enabled voltage / terminal feature with a waveform (raw params)."""
    return feature.enabled and feature.type in _ANCHOR_FEATURES \
        and feature.params.get('waveform', 'none') not in (None, 'none')


def _driven_issues(vctx, physics_spec, path):
    """Error: driven voltages / terminals together with an enabled electrolyte (no superposition)."""
    driven = any(_is_driven(feature) for feature in physics_spec.features)
    electrolyte = any(feature.enabled and feature.type == _ELECTROLYTE_FEATURE for feature in physics_spec.features)
    if driven and electrolyte:
        return [Issue('error', path, 'a voltage or terminal with a waveform cannot be combined with an electrolyte: '
                                     'the driven fields are superposed from static solves, which needs the linear '
                                     'operator without the ionic term')]
    return []


def _driven_waveform_count(physics_spec):
    """Distinct (waveform, frequency, bandwidth) entries of the enabled driven voltages / terminals (raw params)."""
    return len({(feature.params.get('waveform'), str(feature.params.get('frequency')),
                 str(feature.params.get('bandwidth')))
                for feature in physics_spec.features if _is_driven(feature)})


# ---- feature apply / result callbacks (worker thread, GPU) ----
def _apply_voltage(ctx, solver, feature_spec, values, selection):
    """Dirichlet on outer faces (Robin behind a Stern layer); object perimeters hold their boundary cells (times the
    waveform when driven), triangles their outline edges, tetrahedra their interface faces; returns the held region.
    A parameter voltage follows a reused sweep build (set_held_voltage on every grid kind). A non-voltage drive:
    definition_terminals.apply_drive_region."""
    if values[DRIVE_PARAM] != 'voltage':
        return apply_drive_region(ctx, solver, solver.kind, feature_spec, values, selection, terminal=False)
    voltage = drive_value(ctx, values['voltage'])
    waveform = _terminal_waveform(values)
    stern = _stern_capacitance(values)
    for face in selection.outer_faces:
        if waveform is None:
            solver.set_face_bc(face, held_face_bc(voltage, stern))
        else:
            solver.set_driven_face_voltage(face, voltage, waveform, stern)
    hold = outline = None
    if ctx.domain.grid_kind == TRIANGLE_MESH:   # outlines: Dirichlet on their edges (no waveform: validation)
        edges = ctx.boundary_edges(selection.objects) if selection.objects else None
        if edges is not None:
            outline = solver.add_edge_potential(edges, voltage)
        region = solver.add_held_region(FEMHeldRegion(feature_spec.name, float(voltage), tuple(selection.outer_faces),
                                                      edges=edges, stern_capacitance=stern, outline=outline))
    elif ctx.domain.grid_kind == TETRAHEDRON_MESH:   # interfaces: Dirichlet on their faces (no waveform)
        surfaces = ctx.boundary_faces(selection.objects) if selection.objects else None
        if surfaces is not None:
            outline = solver.add_surface_potential(surfaces, voltage)
        region = solver.add_held_region(FEMHeldRegion3D(feature_spec.name, float(voltage),
                                                        tuple(selection.outer_faces), surfaces=surfaces,
                                                        stern_capacitance=stern, outline=outline))
    else:
        mask_window = None
        if selection.objects:
            held_mask = ctx.perimeter_mask(selection.objects)
            hold = solver.add_fixed_potential(held_mask, voltage, waveform, **held_outline(solver, selection.objects))
            mask_window = held_mask[solver.window].copy()
        region = solver.add_held_region(HeldRegion(feature_spec.name, float(voltage), tuple(selection.outer_faces),
                                                   mask_window, waveform, stern))
    follow_drive(ctx, solver, feature_spec, values, 'voltage',
                 lambda value: solver.set_held_voltage(region, value, hold=hold, outline=outline))
    return region


def _apply_terminal(ctx, solver, feature_spec, values, selection):
    """Every selected cell held at the voltage (times the waveform when driven); returns the HeldRegion. A parameter
    voltage follows a reused sweep build (set_held_voltage on every grid kind). A non-voltage drive:
    definition_terminals.apply_drive_region."""
    if values[DRIVE_PARAM] != 'voltage':
        return apply_drive_region(ctx, solver, solver.kind, feature_spec, values, selection, terminal=True)
    voltage = drive_value(ctx, values['voltage'])
    waveform = _terminal_waveform(values)
    held_mask = ctx.domain_mask(selection.entities)
    hold = solver.add_fixed_potential(held_mask, voltage, waveform, **held_outline(solver, selection.entities))
    if ctx.domain.grid_kind == TRIANGLE_MESH:
        region = solver.add_held_region(FEMHeldRegion(feature_spec.name, float(voltage), (),
                                                      elements=solver.element_mask(held_mask), hold=hold))
    elif ctx.domain.grid_kind == TETRAHEDRON_MESH:
        region = solver.add_held_region(FEMHeldRegion3D(feature_spec.name, float(voltage), (),
                                                        elements=solver.element_mask(held_mask), hold=hold))
    else:
        region = solver.add_held_region(HeldRegion(feature_spec.name, float(voltage), (),
                                                   held_mask[solver.window].copy(), waveform))
    follow_drive(ctx, solver, feature_spec, values, 'voltage',
                 lambda value: solver.set_held_voltage(region, value, hold=hold))
    return region


def _apply_source(ctx, solver, feature_spec, values, selection):
    """density (finite under the selection only) added to source_ext on the selected cells."""
    source_mask = ctx.domain_mask(selection.entities)
    solver.add_source(source_mask, ctx.eval_field(values['density'], mask=source_mask))
    return None


_apply_potential_probe, _potential_probe_result = make_point_probe('potential', 'V')


def _make_held_result(kind):
    """result callback of voltage / terminal: one table row [feature, voltage, current | charge] of the latest solve
    (a non-voltage drive: its solved potential)."""
    quantity = _KIND_NAMES[kind].held_quantity

    def held_result(session, solver, region, feature_spec, options):
        flux = solver.held_flux(region)
        voltage = held_voltage(solver, region)
        return {'kind': 'table', 'columns': ['feature', 'voltage', quantity], 'units': ['', 'V', solver.flux_unit],
                'rows': [[region.name, voltage, flux]], 'voltage': voltage, quantity: flux}
    return held_result


# ---- scalar outputs (E5) ----
def _make_scalar_outputs(kind):
    """scalar_outputs: <prefix><feature> per enabled voltage / terminal (+ voltage_<feature> with a non-voltage
    drive), ionic_strength_ / debye_length_<feature> per enabled electrolyte (PotentialPhysics.scalars) and the film
    / shell scalars per enabled contact_layer (definition_contact_layers) and current_shell (definition_shells), the
    electrode_reaction scalars (definition_electrode_reactions),
    exterior_current / exterior_charge with an enabled bem_exterior or infinite_elements (FEMPotentialMixin); invalid,
    repeated or field-named results are skipped (validation reports bad feature names at the feature)."""
    prefixes_by_type = {feature_type: (HELD_SCALAR_PREFIXES[kind],) for feature_type in _ANCHOR_FEATURES}
    prefixes_by_type[_ELECTROLYTE_FEATURE] = tuple(ELECTROLYTE_SCALAR_PREFIXES)
    field_names = frozenset(_KIND_NAMES[kind].renderer_class.field_infos)

    def scalar_outputs(settings_values, physics_spec):
        names = []
        for feature in physics_spec.features:
            if not feature.enabled or not is_identifier(feature.name):
                continue
            prefixes = prefixes_by_type.get(feature.type, ())
            if feature.type in _ANCHOR_FEATURES and drive_of(feature) != 'voltage':
                prefixes += (DRIVE_VOLTAGE_PREFIX,)
            for prefix in prefixes:
                name = f'{prefix}{feature.name}'
                if name not in names and name not in field_names:
                    names.append(name)
        reactions = reaction_scalar_names(physics_spec) if kind == 'currents' else ()
        for name in (*contact_layer_scalar_names(physics_spec, kind), *current_shell_scalar_names(physics_spec, kind),
                     *reactions):
            if name not in names and name not in field_names:
                names.append(name)
        if (enabled_exterior(physics_spec) or has_infinite_elements(physics_spec)) and (
                EXTERIOR_SCALAR_NAMES[kind] not in names):
            names.append(EXTERIOR_SCALAR_NAMES[kind])
        return tuple(names)
    return scalar_outputs


def _with_stored_energy(scalar_outputs):
    """scalar_outputs (called with the model's dimensions) plus stored_energy in 3D models (electrostatics)."""
    def outputs(settings_values, physics_spec, dimensions=None):
        names = scalar_outputs(settings_values, physics_spec, dimensions=dimensions)
        return (*names, STORED_ENERGY_SCALAR) if dimensions == 3 else names
    return outputs


_SCALAR_OUTPUTS_HELP = {
    'currents': 'current_<feature> (A/m; axisymmetric and 3D: A) per enabled voltage / terminal: its table result '
                'current of the last solve. Example derived value {"name": "I_anode", "expression": '
                '"currents_current_anode"}; a voltage sweep gives the I-V curve. A name equal to an output field (a '
                "terminal named source) gets none. Under a mirror plane of the model (a symmetry feature of any "
                "physics, an EM bc_<face> symmetric / antisymmetric): the unfolded structure's value, x 2 per mirror "
                'plane the voltage face or terminal touches (a face on the opposite side does not touch). '
                'voltage_<feature> (V) per enabled voltage / terminal with drive floating or current: its solved '
                'potential. exterior_current (A/m; 3D: A; axisymmetric: A) with a bem_exterior (element meshes) or '
                'infinite_elements: the current the window sends into the unbounded exterior / to infinity (> 0 out; '
                'x 2 per model mirror plane; planar 2D bem_exterior without a grounded plane ~0, its net flux is '
                'held at 0).',
    'electrostatics': 'charge_<feature> (C/m; axisymmetric and 3D: C) per enabled voltage / terminal: its table '
                      'result charge of the last solve. Example {"name": "C_top", "expression": '
                      '"electrostatics_charge_top / V_top"} = the diagonal entry C_top,top of the Maxwell capacitance '
                      'matrix (F/m) when every other electrode is a voltage at 0 V (with floating electrodes it is '
                      'not; the capacitance_matrix feature gives the whole matrix). voltage_<feature> (V) per '
                      'enabled voltage / terminal with drive floating or charge: its solved potential. Per enabled '
                      'electrolyte: ionic_strength_<feature> (mol/L, 1/2 sum z_i^2 c_i) and debye_length_<feature> '
                      '(m; bulk, linearised, at the mean eps_dc of its cells), constants of the build. Under a mirror '
                      "plane of the model (as currents): the unfolded structure's value, x 2 per mirror plane the "
                      'voltage face or terminal touches. exterior_charge (C/m; 3D and axisymmetric: C) with a '
                      'bem_exterior (element meshes) or infinite_elements: the electric flux the window sends into the '
                      'unbounded exterior / to infinity (> 0 out), the net charge it encloses seen from outside (x 2 '
                      'per model mirror plane; planar 2D bem_exterior without a grounded plane ~0, held at 0). '
                      'stored_energy (J, 3D models only): 1/2 int D . E of the window in the discrete form that '
                      'balances the electrodes (without free charge 1/2 sum Q V; eps0 eps_dc |E|^2 / 2 for a '
                      'pyroelectric; an infinite-element layer left out; x 2 per model mirror plane).',
}


# ---- validation helpers (CPU only) ----
def _has_anchor(vctx, physics_spec, settings_values=None):
    """True when an enabled voltage or terminal feature with drive voltage (definition_terminals.anchors: a floating /
    charge / current-driven one does not fix the level), an electrode_reaction with drive voltage, an enabled
    electrolyte with ions or infinite elements exist,
    an antiperiodic phi wrap / periodic_condition fixes the level (no constant mode), or a 3D or axisymmetric
    (settings_values) bem_exterior (ground at infinity; planar 2D holds the net flux instead)."""
    if antiperiodic_wrap(vctx) or has_infinite_elements(physics_spec) or antiperiodic_cut(vctx, physics_spec):
        return True
    if (vctx.spec.is_3d or is_axisymmetric(settings_values)) and enabled_exterior(physics_spec):
        return True
    return any(anchors(feature) or reaction_anchors(feature) or _electrolyte_anchors(vctx, feature)
               for feature in physics_spec.features)


def _double_pockels_issues(spec, material_name, properties, parameters, path) -> list:
    """Refusal (overridable) of a material setting both the diagonal r / r_ii and the crystal tensor pockels_r<I><k>
    (3D models: its third column too): the Pockels transform adds them (e.g. library lithium_niobate_x_cut with a
    crystal entry counts r33 twice)."""
    def nonzero(names):
        return [name for name in names if evaluates_to(properties.get(name), parameters, lambda value: value != 0.0)]
    tensor_names = (*POCKELS_TENSOR_ARRAYS, *(POCKELS_Z_ARRAYS if spec.is_3d else ()))   # 2D reads no third column
    diagonal, tensor = nonzero(('r', 'r_xx', 'r_yy', 'r_zz')), nonzero(tensor_names)
    if not (diagonal and tensor):
        return []
    return [refusal_issue(
        spec, path, f"material '{material_name}' sets both {', '.join(diagonal)} and the crystal tensor "
                    f"{', '.join(tensor)}: electrostatics_em_pockels adds them, counting the Pockels effect twice. "
                    'Keep one: clear r / r_ii (set 0), or drop the crystal entry / set the tensor entries 0',
        'the index change is the sum of both, twice the real one where they describe the same coefficients (right '
        'only when each holds a different part of the tensor)')]


def _seebeck_issues(vctx, physics_spec, path):
    """Warning per material whose own properties (not a library entry's) set a non-zero seebeck while no enabled
    heat_currents_seebeck coupling targets an electric_currents physics: S is then ignored."""
    if any(coupling.enabled and coupling.type == SEEBECK_COUPLING for coupling in vctx.spec.couplings):
        return []
    issues = []
    for material in vctx.spec.materials:
        user_properties = material.properties if isinstance(material.properties, dict) else {}
        value = user_properties.get(SEEBECK_ARRAY)
        if value is not None and not evaluates_to(value, vctx.parameters, lambda number: number == 0.0):
            issues.append(Issue('warning', path, f"material '{material.name}' sets seebeck, but no "
                                                 f'{SEEBECK_COUPLING} coupling is enabled: the Seebeck coefficient '
                                                 'is ignored (add the coupling from a heat physics)'))
    return issues


def _piezoresistive_issues(vctx, path):
    """Warning per material whose own properties (not a library entry's) set a non-zero pi_11 / pi_12 / pi_44 /
    gauge_factor while no enabled solid_currents_piezoresistive coupling targets an electric_currents physics."""
    if any(coupling.enabled and coupling.type == PIEZORESISTIVE_COUPLING for coupling in vctx.spec.couplings):
        return []
    issues = []
    for material in vctx.spec.materials:
        user_properties = material.properties if isinstance(material.properties, dict) else {}
        names = [name for name in PIEZORESISTIVE_ARRAYS if user_properties.get(name) is not None
                 and not evaluates_to(user_properties[name], vctx.parameters, lambda number: number == 0.0)]
        if names:
            issues.append(Issue('warning', path, f"material '{material.name}' sets {', '.join(names)}, but no "
                                                 f'{PIEZORESISTIVE_COUPLING} coupling is enabled: the piezoresistive '
                                                 'coefficients are ignored (add the coupling from a solid mechanics '
                                                 'physics)'))
    return issues


def _material_issues(vctx, physics_spec, kind, path):
    """Material checks over the spec materials, reported once (by the first physics of the type): a non-zero xy
    component with xy^2 >= xx*yy (both kinds); electrostatics: r / r_ii beside a crystal Pockels tensor; currents: no DC
    conductivity anywhere."""
    names = _KIND_NAMES[kind]
    if not reports_model_checks(vctx, physics_spec, names.type_name):
        return []
    parameters = vctx.parameters
    prefix = names.property_prefix
    issues, conducting = [], []
    selected_conductor = False
    for material, properties, _ in merged_materials(vctx):   # as the builder merges them
        if properties is None:   # unknown library / malformed properties (reported at the material): may conduct
            conducting.append(True)
            selected_conductor = selected_conductor or bool(material.selection)
            continue
        has_conductivity = kind == 'currents' and (conducts(properties, parameters, prefix)
                                                   or photoconducts(properties, parameters))
        conducting.append(has_conductivity)
        if not material.selection:
            continue
        selected_conductor = selected_conductor or has_conductivity
        if evaluates_to(properties.get(f'{prefix}_xy'), parameters, lambda value: value != 0.0):
            indefinite = indefinite_cross_term_issue(material.name, properties, parameters, prefix,
                                                     KINDS[kind].schema[f'{prefix}_xx'])
            if indefinite is not None:
                issues.append(indefinite)
        if kind == 'electrostatics':
            issues.extend(_double_pockels_issues(vctx.spec, material.name, properties, parameters, path))

    if kind == 'currents':
        issues.extend(_seebeck_issues(vctx, physics_spec, path))
        issues.extend(_piezoresistive_issues(vctx, path))
    # a conductor smaller than a preview cell can be missed by the raster: no error then
    if kind == 'currents' and conducting_fraction(vctx, conducting) == 0.0 and not selected_conductor:
        issues.append(Issue('error', path, 'no physical cell has a DC conductivity: assign a material with '
                                           'sigma_dc to the domain'))
    return issues


def _field_law_issues(vctx, physics_spec, kind, path) -> list:
    """Coefficients of the physics' own |E| (model.field_laws): a warning where the coupling loop has to iterate one;
    where the physics solves it: no terminal matrix (error), a float32 linear solver (warning)."""
    issues, solved = [], []
    for material, law in field_laws(vctx.spec, vctx.registry, physics_spec.name):
        if law.solved:
            solved.append(material.name)
            continue
        issues.append(Issue('warning', ('material', material.name),
                            f"{law.property_name} depends on |E| of '{physics_spec.name}' and is iterated by the study "
                            f'loop, because {law.reason}. That loop converges only for a weak dependence (for a '
                            'current ~ |E|^n: n up to about 2, a little more with relaxation < 1)'))
    if not solved:
        return issues
    names = ', '.join(solved)
    matrix = MATRIX_FEATURES[kind]
    issues.extend(Issue('error', feature_path(physics_spec, feature),
                        f'a {matrix.replace("_", " ")} needs materials that do not depend on the field '
                        f'({_KIND_NAMES[kind].property_prefix} of {names} does): flux and voltage are not proportional')
                  for feature in physics_spec.features if feature.enabled and feature.type == matrix)
    if validated_linear_precision(vctx, physics_spec) == 'float32':
        issues.append(Issue('warning', path,
                            f'the field-dependent {_KIND_NAMES[kind].property_prefix} of {names} with a '
                            'single-precision linear solver: it is solved to ~1e-3 only, and a layer that conducts '
                            'many decades less than its neighbours loses its field in rounding; use double precision'))
    issues.extend(Issue('warning', feature_path(physics_spec, feature),
                        'the stress uses the energy density E . D / 2, which is wrong in a material whose eps_dc '
                        f'depends on the field ({names}): right only where the body does not touch it')
                  for feature in physics_spec.features
                  if kind == 'electrostatics' and feature.enabled and feature.type == FORCE_FEATURE)
    return issues


def field_law_memory_item(context, mesh, order):
    """Host item of field_law_iteration: unit stiffness and tangent blocks of the law elements, two copies of the
    coefficient tensor; None without a solved law."""
    names = list(dict.fromkeys(material.name for material, law in field_laws(
        context.spec, context.registry, context.physics_spec.name) if law.solved))
    if not names:
        return None
    dimensions = 2 if mesh.kind == TRIANGLE_MESH else 3
    n_local = dimensions + 1 if order == 1 else (dimensions + 1) * (dimensions + 2) // 2
    elements = float(mesh.n_elements)
    values = 2 * n_local ** 2 * painted_fraction(mesh, names) + 2 * dimensions ** 2
    return MemoryEstimate.from_items((), host_items=(
        ('field-dependent material: element matrices of its Newton solve (float64)',
         int(FLOAT64_BYTES * elements * values)),))


def _force_refusal(physics_spec) -> list:
    """electric_currents: an enabled force_calculation is refused with the reason (the type has no feature type of
    that name: this error says why)."""
    return [Issue('error', feature_path(physics_spec, feature),
                  'force_calculation needs the electric displacement D = eps0 eps E, and electric_currents carries no '
                  'permittivity (sigma_dc only: the stationary conduction field has no D of its own): use '
                  'electrostatics (a dielectric), electric_currents_ac (0 Hz gives the DC field with eps_dc) or '
                  'electric_currents_transient')
            for feature in physics_spec.features if feature.enabled and feature.type == 'force_calculation']


def _make_validate(kind):
    """validate(vctx, physics_spec, settings_values) of a potential type: anchor, precision, face / held-object
    conflicts, material checks and the axisymmetric rules."""
    names = _KIND_NAMES[kind]
    flux_feature = names.flux_feature
    boundary_features = frozenset({'voltage', flux_feature})
    held_features = frozenset({'voltage', 'terminal'})

    def validate_physics(vctx, physics_spec, settings_values):
        path = ('physics', physics_spec.name)
        issues = []
        order = azimuthal_order_of(settings_values)
        # an order m != 0 anchors by its m^2 / r^2 term
        if not _has_anchor(vctx, physics_spec, settings_values) and not order:
            alternatives = 'a Voltage boundary condition, a Terminal or an Electrolyte' if KINDS[kind].with_ions \
                else 'a Voltage boundary condition, a Terminal or an Electrode reaction'
            floating = ('; floating / charge / current-driven electrodes do not fix the level, they need such a '
                        'voltage reference' if drive_features(physics_spec) or enabled_reactions(physics_spec) else '')
            issues.append(Issue('error', path,
                                f'a potential solve needs an anchor: add {alternatives} with drive voltage (a pure '
                                f'Neumann problem is singular whatever the sources){floating}'))
        issues.extend(cg_solver_issues(vctx, physics_spec, path))
        issues.extend(face_conflicts(vctx, physics_spec, boundary_features, path,
                                     both={frozenset({flux_feature}): f'one {flux_feature} with the sum'}))
        own_mirrors = feature_mirror_faces(vctx.spec, physics_spec)   # its symmetry faces: no other face feature there
        issues.extend(own_mirror_face_conflicts(vctx, physics_spec, boundary_features, own_mirrors))
        issues.extend(mirror_face_issues(vctx, physics_spec, boundary_features, path, _MIRROR_FACE_CONSEQUENCE,
                                         faces=[face for face in mirror_faces(vctx.spec) if face not in own_mirrors]))
        issues.extend(held_object_conflicts(vctx, physics_spec, held_features, frozenset({flux_feature}), path))
        issues.extend(surface_gap_issues(vctx, physics_spec))
        issues.extend(_material_issues(vctx, physics_spec, kind, path))
        issues.extend(_field_law_issues(vctx, physics_spec, kind, path))
        issues.extend(ferroelectric_refusal(vctx, physics_spec, names.type_name))   # electric_currents_transient only
        if kind == 'currents':
            issues.extend(_force_refusal(physics_spec))
            issues.extend(photovoltaic_issues(vctx, physics_spec))
        if KINDS[kind].with_ions:
            issues.extend(_nonlinear_precision_issues(vctx, physics_spec, settings_values, path))
            issues.extend(_driven_issues(vctx, physics_spec, path))
            issues.extend(pyroelectric_issues(vctx, physics_spec))
        if vctx.spec.is_3d:
            issues.extend(_three_d_issues(vctx, physics_spec, settings_values, kind, path))
        elif is_axisymmetric(settings_values):
            issues.extend(axisymmetric_issues(vctx, physics_spec, path, KINDS[kind].label,
                                              cross_prefix=names.property_prefix))
        issues.extend(azimuthal_order_issues(vctx, physics_spec, path, settings_values))
        if order:
            issues.extend(Issue('error', feature_path(physics_spec, feature),
                                f'a nonlinear electrolyte needs azimuthal_order 0: the Boltzmann charge of an '
                                f"order-{order} potential is no single order (use model 'linear')")
                          for feature in _nonlinear_electrolytes(vctx, physics_spec))
        issues.extend(mapped_domain_issues(vctx, physics_spec, frozenset({flux_feature}), names.property_prefix))
        if on_triangles(vctx, physics_spec):
            issues.extend(_triangle_issues(vctx, physics_spec, order, path))
        if KINDS[kind].with_ions and (on_triangles(vctx, physics_spec) or on_tetrahedra(vctx, physics_spec)):
            issues.extend(_element_electrolyte_issues(vctx, physics_spec, kind))
        return issues
    return validate_physics


def _make_validate_symmetry(kind):
    """validate of the symmetry feature: the shared mirror-feature rules (definition_helpers.mirror_feature_issues:
    Cartesian domain, not the axisymmetric x_lo axis, EM partners mirror the face); the face conflicts are reported
    by the physics validate (own_mirror_face_conflicts)."""
    settings = _SETTINGS[kind]

    def validate_symmetry(vctx, physics_spec, feature_spec, values):
        return mirror_feature_issues(vctx, physics_spec, feature_spec, settings)
    return validate_symmetry


def _triangle_issues(vctx, physics_spec, order, path):
    """Rules on a triangle mesh (FEMPotentialPhysics): azimuthal_order 0, no voltage waveforms (electrolytes:
    _element_electrolyte_issues)."""
    issues = []
    if order:
        issues.append(Issue('error', path, 'azimuthal_order != 0 needs a tensor mesh (rectangular cells): the '
                                           'finite-element potential on triangles solves order 0 only'))
    issues.extend(Issue('error', feature_path(physics_spec, feature),
                        'a voltage waveform needs a tensor mesh (rectangular cells); on triangles use waveform none')
                  for feature in physics_spec.features if isinstance(feature.params, dict) and _is_driven(feature))
    return issues


def _element_electrolyte_issues(vctx, physics_spec, kind) -> list:
    """Errors of electrolytes on triangles / tetrahedra (build backstops: electrolyte_fem.ElectrolyteNewton.refresh,
    add_electrolyte / add_field_law, the 3D system): infinite elements (3D: beside any electrolyte), a
    field-dependent eps_dc, an antiperiodic condition with ions that do not mirror under V -> -V."""
    nonlinear = _nonlinear_electrolytes(vctx, physics_spec)
    issues = []
    if has_infinite_elements(physics_spec):
        refused = nonlinear if not vctx.spec.is_3d else [
            feature for feature in physics_spec.features if feature.enabled and feature.type == _ELECTROLYTE_FEATURE]
        which = 'an electrolyte on tetrahedra' if vctx.spec.is_3d else 'a nonlinear electrolyte'
        remedy = ('use a bem_exterior feature for the open space, or a larger domain' if vctx.spec.is_3d
                  else "use model 'linear', a bem_exterior feature for the open space, or a larger domain")
        issues.extend(Issue('error', feature_path(physics_spec, feature),
                            f'{which} beside infinite_elements is not supported (the ion term is not mapped with '
                            f'the layer): {remedy}') for feature in refused)
    if not nonlinear:
        return issues
    laws = [material.name for material, law in field_laws(vctx.spec, vctx.registry, physics_spec.name) if law.solved]
    if laws:
        issues.extend(Issue('error', feature_path(physics_spec, feature),
                            f"a nonlinear electrolyte beside a material whose {_KIND_NAMES[kind].property_prefix} "
                            f"depends on the field ({', '.join(laws)}) is not supported (two nested nonlinear "
                            "solves): use model 'linear' or a constant value")
                      for feature in nonlinear)
    if antiperiodic_cut(vctx, physics_spec):
        for feature in nonlinear:
            values = vctx.values(_ELECTROLYTE_PARAMS, feature.params)
            if not charge_symmetric(values['concentrations'], values['valences'], values['bulk_potential']):
                issues.append(Issue('error', feature_path(physics_spec, feature),
                                    'an antiperiodic condition with a nonlinear electrolyte needs ions whose charges '
                                    'mirror each other (e.g. 1:1) and bulk_potential 0: otherwise the neighbouring '
                                    'cell does not carry the opposite potential'))
    return issues


_OFF_DIAGONAL_COMPONENTS_3D = ('xy', 'yz', 'xz')


def _off_diagonal_text(names, prefix):
    """Refusal of the materials `names` with a non-zero off-diagonal coefficient in a 3D model (validation, build)."""
    return (f"{', '.join(names)}: {prefix}_xy / _yz / _xz is not zero, and 3D solves use a diagonal {prefix}_xx / "
            '_yy / _zz only: turn the crystal so that its axes lie along x, y and z, or set those entries to 0 in the '
            'material (its values win over a crystal entry) to accept the diagonal approximation')


def _three_d_issues(vctx, physics_spec, settings_values, kind, path):
    """Rules of a 3D model: electric currents on tetrahedra only; electrostatics also on box cells (_box_grid_issues);
    planar geometry and azimuthal_order 0, no voltage waveforms, diagonal coefficients (electrolytes on tetrahedra:
    _element_electrolyte_issues). Mirror planes are fine: held fluxes take the solvers' mirror_factor."""
    names = _KIND_NAMES[kind]
    issues = []
    if not on_tetrahedra(vctx, physics_spec):
        if kind == 'electrostatics':
            issues.extend(_box_grid_issues(vctx, physics_spec, path))
        else:
            issues.append(Issue('error', path, f'{names.label} in a 3D model runs on a tetrahedron mesh only (MeshSpec '
                                               "kind 'tetrahedra'): a 3D rectangular-cell (tensor) mesh is not "
                                               'supported; assign it a mesh of kind tetrahedra'))
    if is_axisymmetric(settings_values) or azimuthal_order_of(settings_values):
        issues.append(Issue('error', path, "geometry 'axisymmetric' and azimuthal_order need a 2D model (this model is "
                                           "3D: size_z is set); use geometry 'planar' and azimuthal_order 0"))
    issues.extend(Issue('error', feature_path(physics_spec, feature),
                        'a voltage waveform needs a 2D model on a tensor mesh; in 3D use waveform none')
                  for feature in physics_spec.features if isinstance(feature.params, dict) and _is_driven(feature))
    for material_name in cross_term_materials(vctx, names.property_prefix, _OFF_DIAGONAL_COMPONENTS_3D):
        issues.append(Issue('error', ('material', material_name),
                            f"{names.label} '{physics_spec.name}': "
                            + _off_diagonal_text((material_name,), names.property_prefix)))
    return issues


def _box_grid_issues(vctx, physics_spec, path) -> list:
    """Errors of electrostatics on a 3D box grid (PotentialPhysics3D) beyond the common 3D rules: a cylindrical sector
    and breakdown_integral (its field lines need tetrahedra in 3D)."""
    issues = []
    if vctx.spec.domain.coordinates != 'cartesian':
        issues.append(Issue('error', path, 'electrostatics on 3D rectangular cells needs Cartesian domain coordinates, '
                                           f"got '{vctx.spec.domain.coordinates}'"))
    issues.extend(Issue('error', feature_path(physics_spec, feature),
                        'breakdown_integral in a 3D model needs a tetrahedron mesh (its field lines are not traced on '
                        '3D rectangular cells)')
                  for feature in physics_spec.features
                  if feature.enabled and feature.type == BREAKDOWN_FEATURE_TYPE.name)
    return issues


# ---- physics factory callbacks ----
def _make_create(kind):
    def create(ctx, physics_spec, values):
        linear_solver = ctx.solvers(physics_spec.name)['linear']
        nonlinear = {name: values[name] for name in (param.name for param in _NONLINEAR_SETTINGS)} \
            if KINDS[kind].with_ions else {}
        if ctx.domain.grid_kind == TRIANGLE_MESH:   # FEM: discretization order
            physics = FEMPotentialPhysics(ctx.domain, kind, order=element_order(values),
                                          axisymmetric=is_axisymmetric(values), linear_solver=linear_solver,
                                          **nonlinear)
            physics.set_mirror_faces(mirror_faces(ctx.spec))
            if kind == 'currents':
                physics.set_reaction_iteration(values['reaction_tolerance'], values['reaction_max_iterations'])
            apply_periodic_conditions(ctx, physics_spec, physics)   # ties before the face / electrode features
            apply_contact_layers(ctx, physics_spec, physics, kind)   # dofs split before anything reads them
            hand_material_parts(ctx, physics_spec, physics, needs_feature=kind == 'currents')
            return physics
        if ctx.domain.grid_kind == TETRAHEDRON_MESH:   # FEM 3D (fem.diffusion3d): element order, diagonal tensors
            from ..mechanics.contact_conduction import announce_contact_links
            physics = FEMPotentialPhysics3D(ctx.domain, kind, order=element_order(values), linear_solver=linear_solver,
                                            **nonlinear)
            physics.set_mirror_faces(mirror_faces(ctx.spec))
            if kind == 'currents':
                physics.set_reaction_iteration(values['reaction_tolerance'], values['reaction_max_iterations'])
            apply_periodic_conditions(ctx, physics_spec, physics)   # ties before the face / electrode features
            apply_contact_layers(ctx, physics_spec, physics, kind)   # dofs split before anything reads them
            announce_contact_links(ctx.spec, physics_spec.name, physics)
            hand_material_parts(ctx, physics_spec, physics, needs_feature=kind == 'currents')
            return physics
        if ctx.spec.is_3d:
            if kind != 'electrostatics':
                raise ValueError(f"{_KIND_NAMES[kind].label} in a 3D model needs a tetrahedron mesh (MeshSpec kind "
                                 "'tetrahedra')")
            if is_axisymmetric(values) or azimuthal_order_of(values):
                raise ValueError("electrostatics in a 3D model takes geometry 'planar' and azimuthal_order 0")
            off_diagonal = cross_term_materials(ctx, 'eps_dc', _OFF_DIAGONAL_COMPONENTS_3D)
            if off_diagonal:
                raise ValueError(_off_diagonal_text(off_diagonal, 'eps_dc'))
            physics = PotentialPhysics3D(ctx.domain, linear_solver=linear_solver, **nonlinear)
            physics.set_mirror_faces(mirror_faces(ctx.spec))
            return physics
        physics = PotentialPhysics(ctx.domain, kind, axisymmetric=is_axisymmetric(values),
                                   azimuthal_order=azimuthal_order_of(values),
                                   linear_solver=linear_solver, **nonlinear)
        physics.set_mirror_faces(mirror_faces(ctx.spec))   # held fluxes of the unfolded structure
        return physics
    return create


def _seebeck_coupled(context) -> bool:
    """Whether an enabled heat_currents_seebeck coupling writes this physics' temperature_gradient slot."""
    return any(coupling.enabled and coupling.type == SEEBECK_COUPLING and coupling.target == context.physics_spec.name
               for coupling in context.spec.couplings)


_SEEBECK_LOAD_ITEM = 'Seebeck load per solve (temperature_gradient slot)'
_IMPRESSED_LOAD_ITEM = 'impressed current load per solve (sources, light)'
_PYROELECTRIC_LOAD_ITEM = 'pyroelectric load per solve (P = p dT)'


_PIEZORESISTIVE_ITEM = 'Piezoresistive transfer and conductivity tensors (per solid solve)'
_PIEZORESISTIVE_PHASE = 'piezoresistive transfer'
# float64 values per element: the transform's Delta, the solid's stress / strain rows, the matrix product and its
# scaled copy (6 each) and the four coefficient copies; the assembly's host Delta copy (6), the adjugate /
# determinant rows (~12) and the new tensor (<= 9)
PIEZORESISTIVE_TRANSFORM_VALUES = 34
PIEZORESISTIVE_HOST_VALUES = 27


def piezoresistive_memory(mesh):
    """piezoresistive.PiezoresistiveChange and FEMPotentialMixin._coupled_tensor: the four coefficient arrays (float32
    per element, build), the coupling buffer and the slot (6 x float32 each, from the first transfer), the
    transform's float64 temporaries (transient) and the host temporaries of each re-assembly."""
    elements = int(mesh.n_elements)
    return MemoryEstimate.from_items(
        ((f'piezoresistive coefficient arrays ({len(PIEZORESISTIVE_ARRAYS)} x float32)',
          len(PIEZORESISTIVE_ARRAYS) * FLOAT32_BYTES * elements),),
        run_items=(('resistivity_change slot and coupling buffer (2 x 6 x float32)', 12 * FLOAT32_BYTES * elements),),
        transient_items=((_PIEZORESISTIVE_PHASE, 'piezoresistive transfer temporaries (float64)',
                          PIEZORESISTIVE_TRANSFORM_VALUES * FLOAT64_BYTES * elements),),
        host_items=(('piezoresistive conductivity tensors (host float64, per assembly)',
                     PIEZORESISTIVE_HOST_VALUES * FLOAT64_BYTES * elements),))


def _seebeck_memory(mesh, order):
    """The temperature_gradient slot and the seebeck array (float32 per axis / per element, quadratic elements: per
    corner; run backend) and the host temporaries of the Seebeck load per solve
    (fem.diffusion.gradient_load_estimates)."""
    axes = 3 if mesh.kind == TETRAHEDRON_MESH else 2
    host, _ = gradient_load_estimates(mesh, order, 'Seebeck load temporaries (host float64, per solve)',
                                      corner_passes=order - 1)
    values = axes * (axes + 1 if order > 1 else 1)
    return MemoryEstimate.from_items(
        ((f'temperature_gradient slot ({values} x float32) and seebeck array', (values + 1) * FLOAT32_BYTES
          * int(mesh.n_elements)),),
        host_items=host)


def _motional_coupled(context) -> bool:
    """Whether an enabled flow_currents_motional_emf coupling (MHD) writes this physics' motional_drive slot."""
    return any(coupling.enabled and coupling.type == MHD_EMF_COUPLING and coupling.target == context.physics_spec.name
               for coupling in context.spec.couplings)


_MOTIONAL_ITEM = 'motional drive, J_z and Lorentz force per solve (motional_drive slot)'
# window arrays read / written per solve by mhd.MotionalCurrents (rhs: two face terms and the divergence; publish:
# the terms again, their centre averages, J_z, the force rows, the Joule terms, the checks' reductions) and by the
# coupling's MotionalDrive transform per transfer (u_x, u_y, B -> six rows)
_MOTIONAL_READS, _MOTIONAL_WRITES = 30, 16


_MOTIONAL_FEM_ITEM = 'motional load, current and Lorentz force per solve (motional_drive slot)'


def _motional_fem_memory(mesh, order):
    """mhd.motional_fem_memory_items on triangles / tetrahedra: the drive, force (and J_z) arrays (build), the
    coupling's buffers (first transfer), the host work of one solve plus the load temporaries
    (fem.diffusion.gradient_load_estimates)."""
    build, run, host = motional_fem_memory_items(int(mesh.n_elements), 3 if mesh.kind == TETRAHEDRON_MESH else 2)
    load, _ = gradient_load_estimates(mesh, order, 'motional load temporaries (host float64, per solve)')
    return MemoryEstimate.from_items(build, run_items=run, host_items=host + load)


def _motional_memory(mesh, window_cells, solve_bytes):
    """mhd.motional_memory_items: the drive, J_z and force arrays (build), the coupling buffers (first transfer), the
    rhs and publish temporaries per solve."""
    build, run, transient = motional_memory_items(int(mesh.n_cells), window_cells, solve_bytes)
    return MemoryEstimate.from_items(build, run_items=run, transient_items=transient)


def _with_scaled_windows(system, context, window_cells, refactorizes) -> tuple:
    """(system, [transient estimate]) of a DiffusionSystem estimate with the three eps0-scaled float32 coefficient
    windows the caller holds through each assembly: on the build peak and, when the run re-assembles, its phases."""
    scaled_bytes = 3 * FLOAT32_BYTES * window_cells
    system = replace(system, gpu_build_peak=system.gpu_build_peak + scaled_bytes)
    if not refactorizes:
        return system, []
    # also beside a run re-assembly and its multigrid re-setup (the phases of `system`); one label per phase: the
    # solve method puts the phases in different steps (assembly / prepare)
    label = 'eps0-scaled coefficient windows (3 x float32)'
    phases = ((('re-assembly', label),)
              + ((('refactorisation', f'{label}, through the solver re-setup'),)
                 if linear_solver_multigrid(context) else ()))
    return system, [MemoryEstimate.from_items(
        transient_items=tuple((phase, text, scaled_bytes) for phase, text in phases))]


def _box_grid_memory(mesh, context, window_cells, n_fields, refactorizes, cudss):
    """Memory of PotentialPhysics3D: n_fields float32 full-grid arrays (PotentialFields3D), the 7-point window system
    with the scaled coefficient windows, the drives / capacitance matrix and a cuDSS factor."""
    from ...model.schema import solver_backend   # where a multigrid setup aggregates
    fields = MemoryEstimate.from_items(((f'fields ({n_fields} x float32)',
                                         n_fields * FLOAT32_BYTES * int(mesh.n_cells)),))
    system = diffusion_system_estimate(window_cells, linear_solver_precision(context), dimensions=3,
                                       factor_entries=window_factor_entries(context, mesh),
                                       mixed=linear_solver_mixed(context), multigrid=linear_solver_multigrid(context),
                                       direct=linear_solver_direct(context), pcg=pcg_linear_solver(context.solvers),
                                       flux=True, backend=solver_backend(context.spec), refactorizes=refactorizes)
    system, scaled = _with_scaled_windows(system, context, window_cells, refactorizes)
    parts = [fields, system, *scaled,
             terminal_memory_estimate(context, mesh, 'electrostatics', solve_bytes=_solve_bytes(context))]
    if cudss:   # DiffusionDirectSolver factorises the kept A_solve
        parts.append(cudss_diffusion_estimate(window_cells, 7 * window_cells, 3, cudss, input_copy=False,
                                              refactorizes=refactorizes, symmetric_known=True))
    return combine(parts)


def _make_memory_estimate(kind):
    """memory_estimate: PotentialFields2D (float32 full grid; + q_joule with currents, + rho_ion with electrostatics)
    plus the window DiffusionSystem (a set xy coefficient: 9-point pattern; electrostatics: + the three eps0-scaled
    float32 coefficient windows PotentialPhysics._coefficients holds through each assembly, on the build peak and, when
    the run re-assembles (_operator_changes, or a reused sweep build repainting a coefficient: refactorizes), its
    re-assembly / re-setup phases) and a
    cuDSS 'linear' factor (fem.diffusion.cudss_diffusion_estimate); element meshes: on the active elements; driven
    terminals: the basis solutions (DC + one per waveform + one per floating / charge / current electrode; superposed
    in place into the fields: run items, first step); tetrahedra: the 3D fields (+ E_z and the z flux) per element +
    the FEM 3D system; the drives' ties / unit source and the matrix feature's columns
    (definition_terminals.terminal_memory_estimate); 3D box cells: PotentialFields3D and the 7-point window
    system (_box_grid_memory; electric currents, refused by validate, nothing)."""
    spec = KINDS[kind]
    n_fields = 7 + int(spec.with_joule) + int(spec.with_ions)

    def estimate(settings_values, mesh, context):
        cudss = cudss_back_end(context.solvers)
        follows_state = _operator_changes(context, spec)
        # a reused sweep build repainting a coefficient re-assembles and sets the solver up per value, in the run
        swept = material_follows_sweep(context, _coefficient_properties(spec, context.spec.is_3d))
        refactorizes = follows_state or swept
        if mesh.kind in FREE_MESH_KINDS:   # FEMPotentialPhysics[3D]: the fields per element + FEM system
            triangles = mesh.kind == TRIANGLE_MESH
            estimator = fem_diffusion_estimate if triangles else fem_diffusion_estimate_3d
            order = element_order(settings_values)
            fraction, names = _active_fraction(context, mesh, kind), _active_materials(context, kind)
            fem_estimate = estimator(mesh, order, element_fields=n_fields + (0 if triangles else 2),
                                     direct=linear_solver_direct(context), multigrid=linear_solver_multigrid(context),
                                     cudss=cudss, refactorizes=refactorizes, active_fraction=fraction,
                                     part=None if names is None else material_part(context.spec, names),
                                     periodic=closed_axes(context.physics_spec, 2 if triangles else 3),
                                     precision=linear_solver_precision(context), mixed=linear_solver_mixed(context),
                                     unsymmetric=kind == 'currents' and enabled_hall(context.physics_spec))
            n_dofs, entries = fem_time_system(mesh, order)
            unknowns = active_dofs(n_dofs, fraction)
            terminals = terminal_memory_estimate(context, mesh, kind, solve_bytes=_solve_bytes(context),
                                                 n_dofs=n_dofs, active=unknowns, nnz=entries * unknowns)
            parts = [fem_estimate, terminals]
            if _seebeck_coupled(context):
                parts.append(_seebeck_memory(mesh, order))
            if piezoresistive_coupled(context):
                parts.append(piezoresistive_memory(mesh))
            if kind == 'currents' and hall_coupled(context.spec, context.physics_spec):
                parts.append(hall_slot_memory(mesh))
            if kind == 'currents' and _motional_coupled(context):   # triangles / tetrahedra
                parts.append(_motional_fem_memory(mesh, order))
            field_law_memory = field_law_memory_item(context, mesh, order)
            if field_law_memory is not None:
                parts.append(field_law_memory)
            if kind == 'currents':
                parts.append(MemoryEstimate.from_items((), host_items=drive_memory_items(context, mesh, order)))
            if kind == 'electrostatics' and any(pyroelectric_source_count(context)):
                parts.append(MemoryEstimate.from_items((), host_items=pyroelectric_static_items(mesh, order)))
            return _with_potential_method(combine(parts), kind, settings_values, context,
                                          follows_state, unknowns, _FEM_UNKNOWNS_TEXTS[order], entries,
                                          fem_order=order, swept=swept,
                                          drives=len(drive_features(context.physics_spec)))
        if context.spec.is_3d:
            if kind != 'electrostatics':
                return MemoryEstimate()
            window_cells = math.prod(mesh.window_axis_cells)
            return _with_potential_method(
                _box_grid_memory(mesh, context, window_cells, n_fields + 2, refactorizes, cudss), kind, settings_values,
                context, follows_state, window_cells, 'one value per cell of the window', 7, swept=swept,
                drives=len(drive_features(context.physics_spec)))
        n_waveforms = _driven_waveform_count(context.physics_spec) if spec.with_ions else 0
        n_drives = len(drive_features(context.physics_spec))   # with waveforms: one stored basis each
        window_cells = window_cell_count(mesh)
        driven_bytes = (n_waveforms + n_drives + 1) * 5 * FLOAT32_BYTES * window_cells if n_waveforms else 0
        fields = MemoryEstimate.from_items(
            ((f'fields ({n_fields} x float32)', n_fields * FLOAT32_BYTES * int(mesh.n_cells)),),
            run_items=((f'driven terminal bases ({n_waveforms} waveforms + {n_drives} floating / flux-driven '
                        'electrodes + DC, 5 x float32 window each)', driven_bytes),))
        cross_term = context.material_sets(spec.coefficient_arrays[2])
        from ...model.schema import solver_backend   # where a multigrid setup aggregates
        system = diffusion_system_estimate(window_cells, linear_solver_precision(context), cross_term=cross_term,
                                           mixed=linear_solver_mixed(context),
                                           multigrid=linear_solver_multigrid(context),
                                           direct=linear_solver_direct(context),
                                           pcg=pcg_linear_solver(context.solvers),
                                           azimuthal=azimuthal_order_of(settings_values) != 0,
                                           wrap=mesh.domain_map is not None and mesh.domain_map.angle_wrap != 'none',
                                           # polar / spherical window: the kept r_c d_angle length array
                                           polar=mesh.domain_map is not None and mesh.domain_map.kind != 'cartesian',
                                           flux=True, dissipation=spec.with_joule,   # _update_derived_fields per solve
                                           backend=solver_backend(context.spec),
                                           conformal=bool(context.spec.solver_defaults.conformal_boundaries),
                                           # Newton / eps(T), sigma(T), a repainting sweep: run re-setups
                                           refactorizes=refactorizes)
        scaled = []
        if spec.coefficient_scale != 1.0:   # eps0 eps_dc: scaled float32 windows alive through assemble (currents: views)
            system, scaled = _with_scaled_windows(system, context, window_cells, refactorizes)
        parts = [fields, system, *scaled,
                 terminal_memory_estimate(context, mesh, kind, solve_bytes=_solve_bytes(context))]
        if kind == 'currents' and _motional_coupled(context):
            parts.append(_motional_memory(mesh, window_cells, _solve_bytes(context)))
        if cudss:   # DiffusionDirectSolver factorises the kept A_solve
            parts.append(cudss_diffusion_estimate(window_cells, (9 if cross_term else 5) * window_cells, 2, cudss,
                                                  input_copy=False, refactorizes=refactorizes, symmetric_known=True))
        return _with_potential_method(combine(parts), kind, settings_values, context, follows_state, window_cells,
                                      'one value per cell of the window', 9 if cross_term else 5,
                                      driven_waveforms=n_waveforms, swept=swept, drives=n_drives)
    return estimate


def _solve_bytes(context) -> int:
    """Bytes per value of the 'linear' solve (float32 / float64)."""
    return FLOAT32_BYTES if linear_solver_precision(context) == 'float32' else FLOAT64_BYTES


_FEM_UNKNOWNS_TEXTS = {1: 'one value per mesh node', 2: 'one value per mesh node and per edge midpoint'}
# kind -> DiffusionWords of its solve method (fem.diffusion.diffusion_solve_method)
_POTENTIAL_WORDS = {
    'currents': DiffusionWords(
        field='the potential', equations='Charge conservation in each cell (as much current leaves as enters)',
        sources_title='Add the current sources',
        sources='The current sources, the held voltages and the boundary conditions become the right-hand side of '
                'the equations.',
        solution='One solve gives the potential everywhere.',
        fields='The solution becomes the potential of every cell, and from it the electric field, the current '
               'density and the Joule heat: the result you plot.',
        equation=(r'-\nabla \cdot \left( \sigma \nabla V \right) &= s \\ V = V_{0} \quad \text{or} \quad '
                  r'\sigma \frac{\partial V}{\partial n} &= J_{\text{in}}'),
        symbols=(('V', 'electric potential'),
                 (r'\sigma', 'electrical conductivity (a tensor for an anisotropic material)'),
                 ('s', 'injected current per volume'), ('V_{0}', 'a held voltage (voltage faces, terminals)'),
                 (r'\frac{\partial V}{\partial n}', 'slope of the potential along the outward normal of a boundary'),
                 (r'J_{\text{in}}', 'a set inward current density (0 on an insulated face)')),
        unknown='V', unknown_text='potential', coefficient=r'\sigma', coefficient_text='electrical conductivity',
        source='s', source_text='injected current per volume', flux_text='current',
        fields_equation=(r'\mathbf{E} = -\nabla V, \quad \mathbf{J} = \sigma \mathbf{E}, \quad '
                         r'p = \mathbf{J} \cdot \mathbf{E}'),
        fields_symbols=((r'\mathbf{E}', 'electric field'), (r'\mathbf{J}', 'current density'),
                        ('p', 'Joule heat per volume'))),
    'electrostatics': DiffusionWords(
        field='the potential', equations="Gauss's law in each cell (the charge inside equals the flux of D out)",
        sources_title='Add the charges',
        sources='The free charges, the held voltages and the boundary conditions become the right-hand side of the '
                'equations.',
        solution='One solve gives the potential everywhere.',
        fields='The solution becomes the potential of every cell, and from it the electric field and the '
               'displacement field D: the result you plot.',
        equation=(r'-\nabla \cdot \left( \varepsilon \nabla V \right) &= \rho \\ V = V_{0} \quad \text{or} \quad '
                  r'\varepsilon \frac{\partial V}{\partial n} &= \sigma_{s}'),
        symbols=(('V', 'electric potential'),
                 (r'\varepsilon', 'permittivity: the vacuum permittivity times the relative permittivity (a tensor '
                                  'for an anisotropic material)'),
                 (r'\rho', 'free charge per volume'), ('V_{0}', 'a held voltage (voltage faces, terminals)'),
                 (r'\frac{\partial V}{\partial n}', 'slope of the potential along the outward normal of a boundary'),
                 (r'\sigma_{s}', 'a set surface charge per area (0 on a face without one)')),
        unknown='V', unknown_text='potential', coefficient=r'\varepsilon', coefficient_text='permittivity',
        source=r'\rho', source_text='free charge per volume', flux_text='displacement',
        fields_equation=r'\mathbf{E} = -\nabla V, \quad \mathbf{D} = \varepsilon \mathbf{E}',
        fields_symbols=((r'\mathbf{E}', 'electric field'), (r'\mathbf{D}', 'displacement field'))),
}
# the ion charge of an electrolyte in electrostatics (rho_ion of the solver): Boltzmann ions (model 'nonlinear') or
# their linearisation about the bulk potential (screening coefficient kappa)
_ION_CHARGE = {
    'nonlinear': (r'\rho_{\text{ion}} &= \sum_{i} z_{i} e n_{i} \, '
                  r'\mathrm{e}^{-z_{i} \left( V - V_{\text{bulk}} \right) / V_{T}}',
                  (('z_{i}', 'valence of ion species i'), ('e', 'elementary charge'),
                   ('n_{i}', 'bulk number density of ion species i'),
                   (r'V_{\text{bulk}}', 'bulk potential of the electrolyte'),
                   ('V_{T}', 'thermal voltage: Boltzmann constant times temperature over e'))),
    'linear': (r'\rho_{\text{ion}} &= -\kappa \left( V - V_{\text{bulk}} \right)',
               ((r'\kappa', 'screening coefficient of the electrolyte, from its ions, valences and temperature'),
                (r'V_{\text{bulk}}', 'bulk potential of the electrolyte'))),
}
# ... and the diagonal term it puts in the cell / element rows (solver._write_ionic_diagonal, electrolyte_fem:
# a loss kappa (V - V_ext) on the electrolyte; nonlinear: the tangent at the last Newton round)
_ION_LOSS = {
    'nonlinear': dict(loss=r'\kappa_{m}',
                      loss_text='how fast the ion charge falls as the potential rises, at the last round (0 off the '
                                'electrolyte): the linearised ion charge moved to the left side',
                      loss_drive=r'\left( \kappa_{m} V_{m} + \rho_{\text{ion}}\left( V_{m} \right) \right)'),
    'linear': dict(loss=r'\kappa', loss_text='screening coefficient (0 off the electrolyte): the ion charge -kappa (V '
                                             '- V_bulk) moved to the left side',
                   loss_drive=r'\kappa V_{\text{bulk}}'),
}


def _with_potential_method(estimate, kind, settings_values, context, refactorizes, unknowns, unknowns_text,
                           row_entries, driven_waveforms=0, fem_order=0, swept=False, drives=0):
    """The estimate with the solve method of a potential physics (fem.diffusion.diffusion_solve_method) as
    PotentialPhysics.step runs it: one solve, re-done only when the operator or a source changed (a nonlinear
    electrolyte: damped Newton rounds; driven terminals: one basis solve per waveform and the DC one, superposed at
    every step; swept: a reused sweep build repaints a coefficient, so the solver is set up per value; drives: the
    floating / charge / current electrodes, definition_terminals.drive_solve_text); fem_order: the Lagrange order on an
    element mesh (0: the finite-volume cells). An optimization study (forward and adjoint solves per design) declares
    none yet."""
    from ...model.schema import solver_backend
    if context.spec.study.type == OPTIMIZATION_STUDY:
        return estimate
    words = _POTENTIAL_WORDS[kind]
    solve_text = ''
    nonlinear = _has_nonlinear_electrolyte(context.physics_spec)
    coupled = any(coupling.enabled and coupling.target == context.physics_spec.name
                  for coupling in context.spec.couplings)
    if kind == 'electrostatics' and any(feature.enabled and feature.type == _ELECTROLYTE_FEATURE
                                        for feature in context.physics_spec.features):
        ions, ion_symbols = _ION_CHARGE['nonlinear' if nonlinear else 'linear']
        first, _, rest = words.equation.partition(r' \\ ')
        words = replace(words, equation=rf'{first} + \rho_{{\text{{ion}}}} \\ {ions} \\ {rest}',
                        symbols=words.symbols + ((r'\rho_{\text{ion}}', 'charge of the electrolyte ions, which follow '
                                                                        'the potential'),) + ion_symbols,
                        **_ION_LOSS['nonlinear' if nonlinear else 'linear'])
    reactions = kind == 'currents' and bool(enabled_reactions(context.physics_spec))
    if reactions:
        equation, symbols = reaction_method_words(words)
        words = replace(words, equation=equation, symbols=symbols)
    if driven_waveforms:
        solve_text = (f'One solve per driving waveform ({driven_waveforms}) and one for the fixed voltages and '
                      'sources give the basis fields; they are solved again only when the matrix changes.')
        words = replace(words, fields=words.fields.replace(': the result you plot.', '') + '. At each time they are '
                        'the fixed-voltage fields plus each waveform value times its basis field.')
    if drives:
        solve_text = (solve_text or words.solution) + drive_solve_text(drives, driven_waveforms, fem_order != 0)
    open_text = (open_boundary_solve_text(context.physics_spec) + exterior_solve_text(context.physics_spec)
                 if fem_order else '')
    if open_text:
        solve_text = (solve_text or words.solution) + open_text
    hall = kind == 'currents' and enabled_hall(context.physics_spec)
    if hall:
        solve_text = (solve_text or words.solution) + (' The magnetic field turns the current sideways, so the matrix '
                                                       'is not symmetric.')
    if nonlinear:
        tolerance = float(settings_values['nonlinear_tolerance'])
        if fem_order:   # electrolyte_fem.ElectrolyteNewton._limited
            damping = 'the setting; a round moves V only logarithmically where the ion charge would grow too fast'
            step = r'V_{m} + \alpha \left( \tilde{V} - V_{m} \right)'
        else:           # core.damped_iteration
            damping = 'the setting; halved while the updates grow'
            step = (r'V_{m} + \alpha \left( \tilde{V} - V_{m} \right), \quad \left| \alpha \left( \tilde{V} - V_{m} '
                    r'\right) \right| \le ' + f'{NEWTON_MAX_STEP:g}' + r' \frac{V_{T}}{\left| z \right|}')
        scale_symbol = () if fem_order else ((r'\frac{V_{T}}{\left| z \right|}', 'thermal voltage over the largest '
                                              'valence: no round moves V by more than a few of it'),)
        repeat = ('Repeat until the potential settles (damped Newton)',
                  'The ion charge of the electrolyte depends on the potential: each round linearises it at the last '
                  'potential, rebuilds the diagonal of the matrix and solves again, until a round changes the '
                  f'potential by less than {tolerance:.3g} of the thermal voltage (at most '
                  f"{int(settings_values['nonlinear_max_iterations'])} rounds).",
                  dict(equation=(r'\left( -\nabla \cdot \varepsilon \nabla + \kappa_{m} \right) \tilde{V} &= \rho + '
                                 r'\rho_{\text{ion}}\left( V_{m} \right) + \kappa_{m} V_{m}, \quad \kappa_{m} = '
                                 r'-\frac{\partial \rho_{\text{ion}}}{\partial V}\left( V_{m} \right) \\ V_{m+1} &= '
                                 + step),
                       symbols=(('V_{m}', 'potential after round m'),
                                (r'\kappa_{m}', 'how fast the ion charge falls as the potential rises, at V_m: it is '
                                                'added to the diagonal of the matrix'),
                                (r'\tilde{V}', "the round's solve: the linearised equation's potential"),
                                (r'\alpha', f"fraction applied, {float(settings_values['nonlinear_relaxation']):g} "
                                            f'({damping})')) + scale_symbol,
                       diagram='newton'))
    elif reactions:
        repeat = reaction_repeat(context.physics_spec, settings_values)
    elif any(law.solved for _, law in field_laws(context.spec, context.registry, context.physics_spec.name)):
        repeat = ('Repeat until the field-dependent material settles (Newton iteration)',
                  'A material value depends on the strength of the electric field: each round replaces it by its '
                  'tangent at the last field, rebuilds the matrix and solves again, until the material carries the '
                  'current or charge that the solved field asks for.', coupled_repeat_teaching(words, True))
    elif refactorizes:
        repeat = ('Repeat until the coupled fields settle',
                  'A material value follows the solved fields of another physics: the matrix is rebuilt with the new '
                  'values and the steps repeat until the fields stop changing.', coupled_repeat_teaching(words, True))
    elif coupled:
        repeat = ('Solve again when a coupled source changes',
                  "A coupling changes the sources: the sources, the solve and the write-back repeat with the same "
                  'matrix, only when the coupled physics change them.', coupled_repeat_teaching(words, False))
    else:
        repeat = None
    method = diffusion_solve_method(
        estimate, words=words, linear=context.solvers.get('linear'), backend=solver_backend(context.spec),
        unknowns=unknowns, unknowns_text=unknowns_text, row_entries=row_entries, refactorizes=refactorizes or swept,
        repeat=repeat, probes=te.diffusion_probe_count(context.physics_spec), solve_text=solve_text,
        fem_order=fem_order, dimensions=3 if context.spec.is_3d else 2,
        axisymmetric=not context.spec.is_3d and is_axisymmetric(settings_values), unsymmetric=hall)
    if method is not None and (nonlinear or reactions):   # the Newton rounds: named once, at the step that repeats
        method = replace(method, steps=method.steps[:-1] + (replace(method.steps[-1], terms=('damped_newton',)),))
    return estimate if method is None else replace(estimate, methods=(method,))


def _has_nonlinear_electrolyte(physics_spec) -> bool:
    """True when an enabled electrolyte feature has model 'nonlinear' (raw params)."""
    return any(feature.enabled and feature.type == _ELECTROLYTE_FEATURE and isinstance(feature.params, dict)
               and feature.params.get('model', 'linear') == 'nonlinear' for feature in physics_spec.features)


def _operator_changes(context, spec) -> bool:
    """Whether the run re-assembles the operator: a nonlinear electrolyte or an electrode reaction (Newton), a
    coefficient of the kind that follows a state field (a piezo / coupling source leaves the build's factor) or a
    piezoresistive / Hall coupling or a coupled light with a photoconductivity (each transfer re-assembles and
    re-factorises)."""
    return (_has_nonlinear_electrolyte(context.physics_spec)
            or material_follows_state(context, _coefficient_properties(spec, context.spec.is_3d))
            or (spec is KINDS['currents'] and (piezoresistive_coupled(context)
                                               or hall_coupled(context.spec, context.physics_spec)
                                               or transferred_photoconductivity(context)
                                               or bool(enabled_reactions(context.physics_spec)))))


def _coefficient_properties(spec, three_d=False) -> tuple:
    """Material property names whose arrays are the kind's operator coefficients (eps_dc / sigma_dc and tensors;
    three_d: the zz component too)."""
    coefficients = set(spec.coefficient_arrays)
    if three_d:
        coefficients.add(spec.coefficient_arrays[0].removesuffix('xx') + 'zz')
    return tuple(name for name, arrays in POTENTIAL_PROPERTY_ARRAYS.items() if coefficients.intersection(arrays))


def _active_fraction(context, mesh, kind) -> float:
    """Element share of the materials joining the FEM system: electric_currents those with sigma_dc > 0 (or an
    electrolyte: all), electrostatics all; fem.diffusion.painted_fraction (1 without material_elements)."""
    names = _active_materials(context, kind)
    return 1.0 if names is None else painted_fraction(mesh, names)


def _active_materials(context, kind):
    """Names of the materials of _active_fraction; None: every element joins."""
    if kind != 'currents' or any(feature.enabled and feature.type == _ELECTROLYTE_FEATURE
                                 for feature in context.physics_spec.features):
        return None
    prefix = _KIND_NAMES[kind].property_prefix
    return possible_material_names(context.spec,
                                   lambda properties: conducts(properties, context.parameters, prefix)
                                   or photoconducts(properties, context.parameters))


# where V is held, for the Jacobi-PCG condition estimate: voltages, terminals and the electrolyte's Debye screening
# (a mass term, counted as held), electrode reactions (a surface mass term, likewise)
_HELD_POTENTIAL = te.HeldValues(feature_types=frozenset({'voltage', 'terminal', _ELECTROLYTE_FEATURE,
                                                         ELECTRODE_REACTION_FEATURE}))


def _make_time_estimate(kind):
    """time_estimate: the DiffusionSystem recipe on the window, re-solved in a time-dependent study only when
    something changed (coupled); triangles / tetrahedra: at the active elements' Lagrange unknowns with their CSR entries
    per row (fem.diffusion.fem_time_system); the extra solves of the drives and the matrix feature
    (definition_terminals.terminal_time_estimate); driven-terminal bases and nonlinear electrolyte Newton loops are
    listed as not estimated."""
    spec = KINDS[kind]

    def estimate(settings_values, mesh, context):
        operator_changes = _operator_changes(context, spec)
        waveforms = _driven_waveform_count(context.physics_spec) if spec.with_ions else 0
        if mesh.kind in FREE_MESH_KINDS:
            unknowns, entries = fem_time_system(mesh, element_order(settings_values))
            unknowns = active_dofs(unknowns, _active_fraction(context, mesh, kind))
            dimensions = 3 if mesh.kind == TETRAHEDRON_MESH else 2
            linear = diffusion_time_estimate(context, unknowns, dimensions, every_step=False, held=_HELD_POTENTIAL,
                                             operator_changes=operator_changes, entries_per_row=entries)
            stencil = 7 if dimensions == 3 else 5
            if _seebeck_coupled(context):   # the Seebeck load beside every solve
                rhs = next(item for item in linear.items if item.label == te.DIFFUSION_RHS_ITEM)
                order = element_order(settings_values)   # quadratic: once for the load, once for J and q_joule
                _, ops = gradient_load_estimates(mesh, order, '', corner_passes=2 * (order - 1))
                linear = te.combine((linear, te.TimeEstimate((te.TimeItem(
                    _SEEBECK_LOAD_ITEM, 'solve', rhs.count, rhs.count_kind, ops, limit=rhs.limit,
                    per_step=rhs.per_step, counter=rhs.counter),))))
            if kind == 'currents' and any(drive_counts(context)):   # int J_0 . grad v per solve
                rhs = next(item for item in linear.items if item.label == te.DIFFUSION_RHS_ITEM)
                _, ops = gradient_load_estimates(mesh, element_order(settings_values), '')
                linear = te.combine((linear, te.TimeEstimate((te.TimeItem(
                    _IMPRESSED_LOAD_ITEM, 'solve', rhs.count, rhs.count_kind, ops, limit=rhs.limit,
                    per_step=rhs.per_step, counter=rhs.counter),))))
            if kind == 'electrostatics' and any(pyroelectric_source_count(context)):   # int P . grad v per solve
                rhs = next(item for item in linear.items if item.label == te.DIFFUSION_RHS_ITEM)
                _, ops = gradient_load_estimates(mesh, element_order(settings_values), '')
                linear = te.combine((linear, te.TimeEstimate((te.TimeItem(
                    _PYROELECTRIC_LOAD_ITEM, 'solve', rhs.count, rhs.count_kind, ops, limit=rhs.limit,
                    per_step=rhs.per_step, counter=rhs.counter),))))
            if kind == 'currents' and _motional_coupled(context):
                # the MHD load, J_z (triangles), J x B and checks beside every solve (host float64; one read of the
                # flow speed)
                rhs = next(item for item in linear.items if item.label == te.DIFFUSION_RHS_ITEM)
                _, ops = gradient_load_estimates(mesh, element_order(settings_values), '')
                stream = te.HostStream(FLOAT64_BYTES * float(mesh.n_elements) * FEM_ELEMENT_VALUES[dimensions][2])
                linear = te.combine((linear, te.TimeEstimate((te.TimeItem(
                    _MOTIONAL_FEM_ITEM, 'solve', rhs.count, rhs.count_kind, (*ops, stream, te.PythonCalls(60)),
                    limit=rhs.limit, per_step=rhs.per_step, counter=rhs.counter),))))
            if piezoresistive_coupled(context):   # transform + tensors beside each re-assembly (bounded by solves)
                rhs = next(item for item in linear.items if item.label == te.DIFFUSION_RHS_ITEM)
                stream = FLOAT64_BYTES * float(mesh.n_elements) * (
                    PIEZORESISTIVE_TRANSFORM_VALUES + PIEZORESISTIVE_HOST_VALUES)
                linear = te.combine((linear, te.TimeEstimate((te.TimeItem(
                    _PIEZORESISTIVE_ITEM, 'solve', rhs.count, 'bounded', (te.HostStream(stream), te.PythonCalls(40)),
                    limit=rhs.limit, per_step=rhs.per_step, counter=rhs.counter),))))
        elif context.spec.is_3d:
            if kind != 'electrostatics':   # refused by validate
                return te.TimeEstimate(not_estimated=('electric currents on a 3D tensor mesh (not supported)',))
            unknowns, dimensions = context.window_cells(), 3
            entries = stencil = 7
            linear = diffusion_time_estimate(context, unknowns, dimensions, every_step=False, held=_HELD_POTENTIAL,
                                             operator_changes=operator_changes)
        else:
            optimization = diffusion_optimization_iterations(context)   # forward + adjoint solve per design evaluation
            cross_term = context.material_sets(spec.coefficient_arrays[2])
            unknowns, dimensions = context.window_cells(), 2
            entries = stencil = 9 if cross_term else 5
            linear = diffusion_time_estimate(context, unknowns, cross_term=cross_term,
                                             every_step=False, held=_HELD_POTENTIAL,
                                             operator_changes=operator_changes or optimization is not None,
                                             iterations=optimization)
            if kind == 'currents' and _motional_coupled(context):   # the MHD drive beside every solve (one sync)
                rhs = next(item for item in linear.items if item.label == te.DIFFUSION_RHS_ITEM)
                value_bytes = _solve_bytes(context)
                linear = te.combine((linear, te.TimeEstimate((te.TimeItem(
                    _MOTIONAL_ITEM, 'solve', rhs.count, rhs.count_kind,
                    (te.elementwise(unknowns, _MOTIONAL_READS, _MOTIONAL_WRITES, value_bytes, launches=90),
                     te.Reduction(unknowns, value_bytes, read_back=True), te.PythonCalls(120)),
                    limit=rhs.limit, per_step=rhs.per_step, counter=rhs.counter),))))
        terminals = terminal_time_estimate(context, kind, element_mesh=mesh.kind in FREE_MESH_KINDS,
                                           unknowns=unknowns, entries=entries, stencil_entries=stencil,
                                           dimensions=dimensions, held=_HELD_POTENTIAL,
                                           operator_changes=operator_changes, waveforms=waveforms)
        if terminals is not None:
            linear = te.combine((linear, terminals))
        missing = []
        if waveforms:
            missing.append('driven terminal basis solves (one per waveform and per floating / charge-driven '
                           'electrode after each operator change)')
        if _has_nonlinear_electrolyte(context.physics_spec):
            missing.append('nonlinear electrolyte Newton iterations (one solve each, on triangles / tetrahedra also '
                           'one assembly and factorisation; priced as one)')
        if any(law.solved for _, law in field_laws(context.spec, context.registry, context.physics_spec.name)):
            missing.append('field-dependent material Newton iterations (one assembly, factorisation and solve each; '
                           'priced as one)')
        if kind == 'currents' and enabled_reactions(context.physics_spec):
            missing.append(reaction_time_gap(context.physics_spec))
        return te.combine((linear, te.TimeEstimate(not_estimated=tuple(missing)))) if missing else linear
    return estimate


# ---- symmetry feature texts ----
_SYMMETRY_TEXTS = {   # kind -> (natural face, flux vector, held quantity, flux feature, source feature)
    'currents': ('zero normal current', 'J', 'current', 'current_density', 'current_source'),
    'electrostatics': ('zero normal D', 'D', 'charge', 'surface_charge', 'charge_density'),
}
_SYMMETRY_DESCRIPTION = {
    kind: ('Even mirror plane on outer faces (x_lo ... z_hi): the face is insulated ({natural}, as an unreferenced '
           'face, so the solve is unchanged) and becomes a model mirror plane (core.mirror): fields unfold V even '
           'across it (the normal E / {vector} component odd, the tangential one even; Unfold mirror planes, '
           'Results.field(unfold=True)), field derived values reaching it add the signed image (the unfolded '
           'structure: even fields integrate x 2, odd ones to 0; max / min include the image), and the '
           '{quantity} of a voltage / terminal whose held face lies on or meets '
           'the plane, or whose held cells (element nodes) reach it, is the unfolded one: x 2 per such plane (table '
           'result and scalar output; a region off the plane keeps its own value, its image is another region). A '
           '{source} on the plane is half the source of the unfolded model; an antisymmetric bias about the plane '
           'is a voltage 0 face instead (the odd mirror of V, not unfolded). Runs on tensor, triangle and '
           'tetrahedron meshes (3D: z faces too; displays unfold x / y only). Errors: a voltage or {flux} feature on '
           'the same face, the x_lo axis of geometry axisymmetric (its r < 0 side unfolds without a feature; the ring '
           'weights already count the revolution) and its x_hi cylinder (no mirror image), polar / spherical '
           'domains (a 1D slab mirrors), another physics with '
           'mirror bc settings (EM) that does not set the face symmetric / antisymmetric, parity_sectors (no odd '
           'potential mirror feature).').format(natural=natural, vector=vector, quantity=quantity, flux=flux,
                                                 source=source)
    for kind, (natural, vector, quantity, flux, source) in _SYMMETRY_TEXTS.items()}


# ---- type descriptions ----
_COMMON_DESCRIPTION = (
    'finite volumes on the physical window, outputs edge-extended into an EM PML ring. Unreferenced outer faces are '
    'insulated ({insulated}); two boundary features on a face are refused. Needs an anchor: '
    '{anchor} (a pure Neumann problem is singular). 2D units per m of depth: {units} (axisymmetric and 3D: whole '
    'totals). E_x / E_y and {flux} are face fluxes averaged to the cell centres ({field_zero}; {flux} include the xy '
    'cross flux, E stays -grad V){joule} A stationary study iterates it with the couplings and state-dependent '
    'properties ({state_example}); time_dependent re-solves only when {coefficient}, a boundary condition, a held '
    'potential or a source changed ({cadence}).')
_PHYSICS_DESCRIPTIONS = {
    'currents': 'Quasi-static -div(sigma_dc grad V) = s - div J_0, s the current_source features plus the coupled '
                'slot, J_0 the impressed_current features and the photovoltaic current of light (light_intensity '
                'features, em_modes_currents_light; material photovoltaic_x / _y / _z, its photoconductivity adds '
                'to sigma_dc; triangle and tetrahedron meshes), ' +
                _COMMON_DESCRIPTION.format(
                    insulated='zero normal current',
                    anchor='a voltage or terminal touching every conducting region',
                    units='currents A/m, conductances S/m, resistances Ohm m',
                    flux='J_x / J_y', field_zero='E = 0 in non-conducting cells, E and J = 0 in held cells',
                    joule='; q_joule [W/m^3] = each face dissipation split between its two cells by half-cell '
                          'resistance, so its window integral equals the sum over voltage / terminal features of V * '
                          'current plus V times the current_source and inward current_density (currents_heat_joule '
                          'hands it to heat).',
                    state_example='sigma_dc of heat_T', coefficient='sigma_dc',
                    cadence='sigma_dc(T) is rewritten right after each heat step: leave every at 1 so the currents '
                            're-solve before the Joule power goes to heat'),
    'electrostatics': 'Quasi-static -div(eps0 eps_dc grad V) = rho_free + rho_ion - div P, rho_free the charge_density '
                      'features plus the coupled slot, rho_ion the electrolyte features, P = p (T - T_ref) the '
                      'pyroelectric polarisation of materials with pyroelectric_x / _y / _z (triangle / tetrahedron '
                      'meshes; T - T_ref of temperature_change features and heat_electric_pyroelectric), part of D, '
                      + _COMMON_DESCRIPTION.format(
                          insulated='zero normal D',
                          anchor='one voltage, terminal or electrolyte anywhere (every cell is a dielectric)',
                          units='charges C/m, capacitances F/m (charge / voltage of a terminal with every other '
                                'held region a voltage at 0 V is the Maxwell diagonal C_ii; the capacitance_matrix '
                                'feature gives the whole matrix and the circuit elements)',
                          flux='D_x / D_y', field_zero='E = D / (eps0 eps_dc) without eps_dc_xy, both 0 in held '
                                                       'cells', joule='.',
                          state_example='eps_dc of heat_T', coefficient='eps_dc',
                          cadence='a state-dependent eps_dc re-solves at the cadence of the physics it reads; a '
                                  'voltage or terminal waveform writes its superposition every step instead'),
}


_TRIANGLE_DESCRIPTION = (
    ' Triangle meshes (planar or axisymmetric): elements of the discretization order, V nodal; a voltage on objects '
    'holds their outline edges, a terminal every node of its elements, object current_density / surface_charge is an '
    "outline edge source (both sides), a probe reads the point's node; held currents / charges are reactions (exact "
    'Gauss balance); E, J / D and q_joule are element means (q_joule integrates to V * I); electrolytes have no ions '
    'in terminal elements (a selected voltage object carries ions); no waveforms or azimuthal_order. Element '
    'meshes (2D and 3D) take infinite_elements (open space, ground at infinity) and periodic_condition (periodic / '
    "antiperiodic / sector ties) features; planar Cartesian rectangular cells take infinite_elements as a 'cartesian' "
    'frame of cells.')
_TETRAHEDRA_TEXTS = {   # kind -> (coefficient prefix, flux feature, held quantity, unit, outputs, z flux, balance)
    'currents': ('sigma_dc', 'current_density', 'current', 'A', 'J_x / J_y and q_joule', 'J_z',
                 '; the integral of q_joule equals the sum of V * I'),
    'electrostatics': ('eps_dc', 'surface_charge', 'charge', 'C', 'D_x / D_y', 'D_z', ''),
}
_BOX_GRID_TEXTS = {
    'currents': ' 3D models (size_z set) need a tetrahedra mesh (a 3D tensor mesh is a validation error): elements of '
                'the discretization order,',
    'electrostatics': ' 3D models (size_z set) run on box cells or tetrahedra. Box cells: finite volumes with one V '
                      'per cell on the grid of em_fdtd_3d / em_fdfd_3d / em_eme_3d in the same model, so '
                      'electrostatics_em_pockels hands E_x, E_y and E_z over cell by cell (an electro-optic '
                      'modulator); diagonal eps_dc_xx / _yy / _zz, voltages, terminals (floating and charge-driven '
                      'too), surface and volume charges, electrolytes, capacitance_matrix (F), force_calculation, '
                      'Cartesian coordinates only; electrodes are staircased. Tetrahedra: elements of the '
                      'discretization order,'}
_TETRAHEDRA_DESCRIPTION = {
    kind: (_BOX_GRID_TEXTS[kind] + f' diagonal {prefix}_xx / _yy / _zz ({prefix}_zz set by the isotropic {prefix}; '
           f'{prefix}_xy / _yz / _xz are validation errors); a voltage on objects holds their interface faces, a '
           f'terminal every node of its elements, object {flux} is a sheet source on the interface faces (both '
           f'sides); held {quantity}s are reactions in {unit} (exact Gauss balance{balance}); E, {outputs} are element '
           f'means, plus 3D-only output fields E_z, {flux_z}, {prefix}_zz (not in expressions), sampled on the uniform '
           'mesh lattice. Mirror planes of the model (symmetry faces, x_lo ... z_hi) count held totals of the unfolded '
           'structure as in 2D. Not in 3D (validation errors): voltage waveforms, axisymmetric / '
           'azimuthal_order.')
    for kind, (prefix, flux, quantity, unit, outputs, flux_z, balance) in _TETRAHEDRA_TEXTS.items()}


def _make_mesh_method(kind):
    """mesh_method: how the type solves on mesh_kind (finite volumes, triangles, tetrahedra) and, as problems, the
    element-mesh and 3D rules validation reports (electric currents on a 3D tensor mesh, waveforms)."""
    names = _KIND_NAMES[kind]

    def mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
        order = 'quadratic' if element_order(settings_values) == 2 else 'linear'
        three_d = spec.is_3d
        text = {TRIANGLE_MESH: f'Finite elements on triangles ({order} elements).',
                TETRAHEDRON_MESH: f'Finite elements on tetrahedra ({order} elements, the material values given per '
                                  'axis x, y and z).'}.get(mesh_kind, 'Finite volumes on rectangular cells.')
        problems = []
        if three_d and mesh_kind == TENSOR_MESH and kind == 'electrostatics':
            text = 'Finite volumes on 3D rectangular cells, the material values given per axis x, y and z.'
        elif three_d and mesh_kind != TETRAHEDRON_MESH:
            problems.append(f'{names.label} in 3D needs a tetrahedron mesh: change the mesh kind to tetrahedra.')
        if not (three_d or mesh_kind == TRIANGLE_MESH):
            return text, problems
        features = [feature for feature in physics_spec.features
                    if feature.enabled and isinstance(feature.params, dict)]
        if any(feature.type in _ANCHOR_FEATURES and feature.params.get('waveform', 'none') not in (None, 'none')
               for feature in features):
            problems.append('Voltage waveforms need a 2D model on rectangular cells: use a constant voltage.')
        return text, problems
    return mesh_method


# ---- optimization study (core.fv_adjoint): design_region / adjoint_objective of each kind ----
def _design_refusal(feature):
    """Why an enabled feature leaves the linear steady solve the diffusion adjoint covers (None: it does not)."""
    if _is_driven(feature):
        return 'a driven waveform solves a superposition of bases'
    if feature.type == _ELECTROLYTE_FEATURE and feature.params.get('model', 'linear') == 'nonlinear':
        return 'a nonlinear electrolyte makes the solve nonlinear'
    if feature.type == ELECTRODE_REACTION_FEATURE:
        return 'the kinetics of an electrode reaction make the solve nonlinear'
    return design_refusal(feature)   # non-voltage drives, terminal matrices


_DESIGN_FEATURES = {
    'currents': diffusion_design_features('DC conductivity', 'S/m', 1e3, 1e7, 'potential', 'V',
                                          refusal=_design_refusal),
    'electrostatics': diffusion_design_features('DC relative permittivity', '1', 1.0, 10.0, 'potential', 'V',
                                                refusal=_design_refusal),
}


# ---- type factory ----
def _potential_physics_type(kind):
    """PhysicsType of one potential kind ('currents' -> electric_currents, 'electrostatics' -> electrostatics)."""
    names = _KIND_NAMES[kind]
    spec = KINDS[kind]
    quantity, coefficient = names.held_quantity, names.coefficient_text
    held_result = _make_held_result(kind)
    if kind == 'currents':
        flux_feature_type = FeatureType(
            'current_density', 'Current density', 'boundary_condition', 'boundary', surface_kinds=SURFACE_KINDS,
            params=(Param('current_density', 'float', 1e4, label='Inward current density', unit='A/m^2',
                          help='> 0 injects current into the domain or the object, < 0 extracts it.',
                          tip='Current per area flowing into the domain or object; negative values draw current '
                              'out.\n\nIt does not set the voltage level, so a voltage or terminal is still needed.'),),
            summary='Feeds a given current per area in through the selected domain edges or object boundaries. The '
                    'current must leave through a voltage or terminal.' + SURFACE_SUMMARY,
            description='Prescribed normal current density. Outer faces: a Neumann condition; object perimeters: '
                        'current_density * perimeter length / cell area into the boundary cells inside the object '
                        '(true perimeter length to ~2 %; conformal_boundaries: per cut-cell chord of the drawn '
                        'outline). Does not anchor the solve: the current must leave through a voltage or terminal.'
                        + SURFACE_TEXT,
            apply=make_apply_inward_flux('current_density'), grids=_FEM_GRIDS)
    else:
        flux_feature_type = FeatureType(
            'surface_charge', 'Surface charge', 'boundary_condition', 'boundary', surface_kinds=SURFACE_KINDS,
            params=(Param('surface_charge', 'float', 1e-6, label='Surface charge', unit='C/m^2',
                          help='> 0 raises V.',
                          tip='Charge per area on the selected domain edges or object boundaries; positive charge '
                              'raises the potential.\n\n'
                              'It does not set the potential level, so a voltage or terminal is still needed.'),),
            summary='Places a fixed charge per area on the selected domain edges or object boundaries.'
                    + SURFACE_SUMMARY,
            description='Prescribed surface charge. Outer faces: a Neumann condition D.n = surface_charge into the '
                        'domain (nothing beyond the face); object perimeters: surface_charge * perimeter length / cell '
                        'area in the boundary cells inside the object (true perimeter length to ~2 %; '
                        'conformal_boundaries: per cut-cell chord of the drawn outline). Does not anchor the solve.'
                        + SURFACE_TEXT,
            apply=make_apply_inward_flux('surface_charge'), grids=_FEM_GRIDS)
    source_feature_type = FeatureType(
        'current_source' if kind == 'currents' else 'charge_density',
        'Current source' if kind == 'currents' else 'Charge density', 'domain_condition', 'domain',
        params=(Param('density', 'float', 1e12 if kind == 'currents' else 1e-3,
                      label='Injected current per volume' if kind == 'currents' else 'Charge density',
                      unit='A/m^3' if kind == 'currents' else 'C/m^3', field_dependent=True,
                      help=_SOURCE_PARAM_HELP[kind], tip=_SOURCE_PARAM_TIPS[kind]),),
        summary=_SOURCE_SUMMARIES[kind], description=_SOURCE_DESCRIPTION[kind], apply=_apply_source,
        grids=_FEM_GRIDS)
    driven_params = _WAVEFORM_PARAMS if spec.with_ions else ()   # electrostatics only
    driven_validate = _validate_driven if spec.with_ions else None
    stern_params = _STERN_PARAMS if spec.with_ions else ()   # electrostatics only
    drive_params = (drive_param(kind),)   # definition_terminals: voltage | floating | charge / current
    features = (
        FeatureType('voltage', 'Voltage', 'boundary_condition', 'boundary', surface_kinds=SURFACE_KINDS,
                    params=drive_params + (_voltage_param(kind, 'Held on the selected outer faces or in the '
                                                          'boundary cells inside the selected objects.',
                                                          'Potential held on the selected domain edges, or in the '
                                                          'boundary cells just inside the selected objects.'),
                                           target_param(kind)) + driven_params + stern_params,
                    validate=with_drive_validation(kind, _validate_electrostatic_voltage if spec.with_ions else None),
                    result_kind='table',
                    summary=_VOLTAGE_SUMMARIES[kind] + SURFACE_SUMMARY,
                    description='Fixed potential (Dirichlet): outer faces at the face (half-cell conductance 2 '
                                f'{coefficient} / dx); on object perimeters the boundary cells inside the object are '
                                'held, the value on their faces toward the free cells (the window edge is no '
                                f'perimeter: select the outer face). Anchors the solve. {_DRIVE_TEXT[kind]} '
                                f'{_HELD_RESULT_TEXT[kind]}{SURFACE_TEXT}',
                    apply=_apply_voltage, result=held_result, grids=_FEM_GRIDS),
        FeatureType('terminal', 'Terminal', 'domain_condition', 'domain',
                    params=drive_params + (_voltage_param(kind, 'Held in every selected cell (times the waveform '
                                                          'when one is set).',
                                                          'Voltage the selected domains are held at for the whole '
                                                          'run.'),
                                           target_param(kind)) + driven_params,
                    validate=with_drive_validation(kind, driven_validate),
                    result_kind='table',
                    summary=_TERMINAL_SUMMARIES[kind],
                    description=f'Holds every selected cell at the voltage ({quantity} flows in or out freely), the '
                                'value on their faces toward the free cells (half-cell conductance 2 '
                                f"{coefficient} / dx of the free neighbour, whatever the held cells' own); anchors "
                                f'the solve. {_TERMINAL_BODY_TEXT[kind]} {_DRIVE_TEXT[kind]} '
                                f'{_HELD_RESULT_TEXT[kind]}',
                    apply=_apply_terminal, result=held_result, grids=_FEM_GRIDS),
        flux_feature_type,
        FeatureType(_SYMMETRY_FEATURE, 'Symmetry', 'boundary_condition', 'boundary', allow_interior=False,
                    summary='Makes the selected domain edges mirror planes, so only half (or a quarter) of a '
                            'structure that is the same on both sides of them needs to be drawn.',
                    description=_SYMMETRY_DESCRIPTION[kind], validate=_make_validate_symmetry(kind),
                    grids=_FEM_GRIDS),
        source_feature_type,
        FeatureType('potential_probe', 'Potential probe', 'probe', 'point',
                    object_kinds=('point',), max_entities=1, result_kind='timeseries',
                    summary='Records the electric potential at a point after every solve.',
                    description=_PROBE_DESCRIPTION,
                    apply=_apply_potential_probe, result=_potential_probe_result, validate=validate_points_inside,
                    grids=_FEM_GRIDS),
        *_DESIGN_FEATURES[kind],
        matrix_feature_type(kind, _FEM_GRIDS),   # capacitance_matrix / conductance_matrix (definition_terminals)
        infinite_elements_feature(kind),   # open space around the model (open_boundaries.py; element meshes)
        periodic_feature(kind),   # periodic / antiperiodic / sector ties (open_boundaries.py; element meshes)
        contact_layer_feature(kind),   # thin films / contact resistances (definition_contact_layers; element meshes)
        current_shell_feature(kind),   # thin conducting / dielectric shells (definition_shells; element meshes)
        bem_exterior_feature(kind),   # exact open exterior by FEM-BEM (definition_bem_exterior; element meshes)
    )
    if spec.with_ions:
        features += (FeatureType(
            _ELECTROLYTE_FEATURE, 'Electrolyte', 'domain_condition', 'domain', params=_ELECTROLYTE_PARAMS,
            summary='Fills the selected domains with a salt solution whose mobile ions screen the electric field '
                    'within a short distance (the Debye length). The linear model suits potentials well below 25 '
                    'millivolts, the nonlinear one larger potentials; it also fixes the potential level, so no voltage '
                    'is needed.',
            description=_ELECTROLYTE_DESCRIPTION, apply=_apply_electrolyte, validate=_validate_electrolyte,
            memory_estimate=_electrolyte_memory_estimate, grids=_FEM_GRIDS),)
        features += (ELECTROSTATIC_FORCE_FEATURE,)   # force_calculation (forces.py); currents has no D
        features += (BREAKDOWN_FEATURE_TYPE,)   # breakdown_integral (breakdown.py): field lines of E
        features += (pyroelectric_feature(),)   # temperature_change (definition_pyroelectric; element meshes)
    else:   # Butler-Volmer, Tafel, linear kinetics (definition_electrode_reactions; element meshes)
        features += (electrode_reaction_feature(), *hall_features(),
                     *photovoltaic_features())   # impressed_current, light_intensity (element meshes)
    features += space_charge_features(kind)   # free charge: table, curve along a boundary (element meshes)
    scalar_outputs = with_force_scalars(with_breakdown_scalars(_make_scalar_outputs(kind)))
    if kind == 'electrostatics':
        scalar_outputs = _with_stored_energy(scalar_outputs)
    field_infos = tuple(names.renderer_class.field_infos.values())
    state_infos = tuple(info for info in field_infos   # computed on read, not in state()
                        if info.name not in ION_CONCENTRATION_FIELDS and info.name != DESIGN_DENSITY_INFO.name) + (
        FieldInfo(FIELD_MAGNITUDE, 'Electric field magnitude', unit='V/m', parity='scalar'),)   # solver.LazyState
    return PhysicsType(
        name=names.type_name,
        label=names.label,
        default_instance_name=names.instance_name,
        family='',
        group='electrical',
        coordinate_grids=('cartesian', 'polar'),
        # 1D (symmetry 2.20): a 2D Domain one cell across, Automatic linear solver 'banded'; 3D: tetrahedra, and
        # electrostatics also box cells (PotentialPhysics3D)
        dimensions=(1, 2, 3),
        spaces_2d=('planar', 'cross_section', 'axisymmetric'),
        space_settings=AXISYMMETRIC_SPACE_SETTINGS,
        description=_PHYSICS_DESCRIPTIONS[kind] + _TRIANGLE_DESCRIPTION + _TETRAHEDRA_DESCRIPTION[kind],
        summary=_PHYSICS_SUMMARIES[kind],
        settings=_SETTINGS[kind],
        features=features,
        # triangles: FEMPotentialPhysics (solver_fem.py); tetrahedra: FEMPotentialPhysics3D (3D models)
        grids=(TENSOR_MESH, TRIANGLE_MESH, TETRAHEDRON_MESH),
        mesh_method=_make_mesh_method(kind),
        mesh_periodic_axes=periodic_mesh_axes,   # periodic_condition: matched opposite window sides
        material_properties=_MATERIAL_PROPERTIES[kind],
        unset_values=CURRENTS_UNSET_VALUES if kind == 'currents' else ELECTROSTATICS_UNSET_VALUES,
        material_schema=spec.schema,
        # electrostatics: the Pockels tensor and pyroelectric_x / _y / _z (a material setting one); currents: S,
        # allocated by heat_currents_seebeck, pi_11 / pi_12 / pi_44 / gauge_factor, by solid_currents_piezoresistive,
        # and the photovoltaic and Pockels values when a material sets one
        optional_material_schema={**OPTIONAL_POCKELS_SCHEMA, **OPTIONAL_PYROELECTRIC_SCHEMA}
        if kind == 'electrostatics' else {
            **OPTIONAL_SEEBECK_SCHEMA, **OPTIONAL_PIEZORESISTIVE_SCHEMA, **OPTIONAL_LIGHT_SCHEMA,
            **CURRENTS_POCKELS_SCHEMA, **CURRENTS_SPACE_CHARGE_SCHEMA},
        state_fields=state_infos,
        # E_z, z flux, zz: 3D only, both mesh kinds (J_z also 2D with a motional drive, tensor or triangles, as the
        # Lorentz force fields: MHD couplings; lorentz_force_z on tetrahedra only)
        output_fields=field_infos + tuple(THREE_D_FIELD_INFOS[kind].values()) + (
            tuple(MHD_FIELD_INFOS_3D.values()) if kind == 'currents' else ())
        + tuple(SPACE_CHARGE_FIELD_INFOS.values()),   # element meshes (currents: with a space_charge feature)
        source_slots={spec.slot: _SLOT_DOCS[kind],
                      **({**_SEEBECK_SLOT_DOC, **_PIEZORESISTIVE_SLOT_DOC, **HALL_SLOT_DOC,
                          **_MOTIONAL_SLOT_DOC, **LIGHT_SLOT_DOC}
                         if kind == 'currents' else PYROELECTRIC_SLOT_DOC)},
        supported_studies=(STATIONARY_STUDY, TIME_DEPENDENT_STUDY, OPTIMIZATION_STUDY),
        default_study={'type': STATIONARY_STUDY},
        uses_dispersion=False,
        solver_roles={'linear': CG_DIFFUSION_LINEAR_ROLE},
        backends=('gpu', 'cpu'),   # numpy twins of the system / field kernels
        conformal_boundaries=True,   # cut cells (held edges, insulated walls, perimeter fluxes; 2D)
        conformal_coordinates=('cartesian', 'polar', 'spherical'),   # cut cells on the logical (r, angle) cells too
        create=_make_create(kind),
        validate=_make_validate(kind),
        memory_estimate=_make_memory_estimate(kind),
        time_estimate=with_breakdown_time(_make_time_estimate(kind)),
        # the film split and matrices (definition_contact_layers), the shell matrices (definition_shells), the BEM
        # exterior block (definition_bem_exterior)
        build_time_estimate=with_exterior_build_time(with_shell_build_time(contact_layer_build_time)),
        scalar_outputs=scalar_outputs,
        scalar_outputs_dimensions=True,   # force scalars: planar 2D force_x / _y, torque_z only; stored_energy: 3D
        scalar_outputs_help=_SCALAR_OUTPUTS_HELP[kind] + FILM_SCALARS_HELP[kind] + SHELL_SCALARS_HELP[kind] + (
            force_scalars_help(None) + BREAKDOWN_SCALARS_HELP if spec.with_ions else REACTION_SCALARS_HELP),
    )


ELECTRIC_CURRENTS = _potential_physics_type('currents')
ELECTROSTATICS = _potential_physics_type('electrostatics')


def _selftest_cases():
    """The potential SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests import SELFTEST_CASES
    from .selftests_axisymmetric import AZIMUTHAL_SELFTEST_CASES
    from .selftests_bem import BEM_EXTERIOR_SELFTEST_CASES
    from .selftests_breakdown import BREAKDOWN_SELFTEST_CASES
    from .selftests_contact_layers import CONTACT_LAYER_SELFTEST_CASES
    from .selftests_boundary_currents import BOUNDARY_CURRENT_DC_SELFTEST_CASES
    from .selftests_coordinates import COORDINATE_SELFTEST_CASES
    from .selftests_electrode_reactions import ELECTRODE_REACTION_SELFTEST_CASES
    from .selftests_electrolyte import ELECTROLYTE_SELFTEST_CASES
    from .selftests_fem import FEM_SELFTEST_CASES
    from .selftests_field_law import FIELD_LAW_SELFTEST_CASES
    from .selftests_fem3d import FEM_3D_SELFTEST_CASES
    from .selftests_forces import FORCE_SELFTEST_CASES
    from .selftests_hall import HALL_SELFTEST_CASES
    from .selftests_mirror import MIRROR_SELFTEST_CASES
    from .selftests_open_boundaries import OPEN_BOUNDARY_SELFTEST_CASES
    from .selftests_outer_contact_layers import OUTER_CONTACT_LAYER_SELFTEST_CASES
    from .selftests_shells import CURRENT_SHELL_SELFTEST_CASES
    from .selftests_tensor3d import TENSOR_3D_SELFTEST_CASES
    from .selftests_terminal_network import TERMINAL_NETWORK_SELFTEST_CASES
    from .selftests_terminals import TERMINAL_SELFTEST_CASES
    return (SELFTEST_CASES + AZIMUTHAL_SELFTEST_CASES + COORDINATE_SELFTEST_CASES + FEM_SELFTEST_CASES
            + FEM_3D_SELFTEST_CASES + ELECTROLYTE_SELFTEST_CASES + MIRROR_SELFTEST_CASES
            + TERMINAL_NETWORK_SELFTEST_CASES + TERMINAL_SELFTEST_CASES + FORCE_SELFTEST_CASES
            + BREAKDOWN_SELFTEST_CASES + OPEN_BOUNDARY_SELFTEST_CASES + CONTACT_LAYER_SELFTEST_CASES
            + CURRENT_SHELL_SELFTEST_CASES + FIELD_LAW_SELFTEST_CASES + BEM_EXTERIOR_SELFTEST_CASES
            + BOUNDARY_CURRENT_DC_SELFTEST_CASES + ELECTRODE_REACTION_SELFTEST_CASES
            + OUTER_CONTACT_LAYER_SELFTEST_CASES + TENSOR_3D_SELFTEST_CASES + HALL_SELFTEST_CASES)


def register(registry):
    """Both potential types, then the selftest loader; then electric_currents_ac (definition_ac, which imports this
    module's sigma_dc / eps_dc Params), electric_currents_transient and electrostatics_bem (definition_bem)."""
    from .definition_ac import register as register_ac
    registry.register_physics(ELECTRIC_CURRENTS)
    registry.register_physics(ELECTROSTATICS)
    registry.register_selftests(_selftest_cases)
    register_ac(registry)
    from .definition_transient import register as register_transient   # electric_currents_transient, after AC
    register_transient(registry)
    from .definition_bem import register as register_bem   # electrostatics_bem (boundary elements)
    register_bem(registry)
