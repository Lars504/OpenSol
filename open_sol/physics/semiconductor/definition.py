"""Model-layer definition of the physics type 'drift_diffusion' (settings, doping / contact / gate / generation
features, material vocabulary, validation, memory estimate) plus its selftests. Loaded lazily by the
registry (physics/semiconductor/__init__.py must not import it); its EM couplings live in
coupling/definitions_semiconductor.py."""
import math
from dataclasses import replace
from typing import NamedTuple

from ...core import time_estimate as te
from ...core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.factor_count import box_dissection_entries
from ...core.mirror import mirror_faces
from ...core.memory_estimate import (COMPLEX128_CSR_ENTRY_BYTES, FLOAT32_BYTES, FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES,
                                     MemoryEstimate, host_counted_lu_bytes, phase_before_items, solver_items,
                                     superlu_host_bytes)
from ...core.solve_method import HeldObject, MethodStep, SolveMethod
from ...fem.diffusion import FEM_FILL_FACTOR
from ...fem.diffusion3d import FEM_FILL_FACTOR_3D
from ...model.definition_helpers import (AXISYMMETRIC_SPACE_SETTINGS, CUDSS_LINEAR_ROLE, axisymmetric_issues,
                                         coupling_target, evaluates_to, geometry_param, held_object_conflicts,
                                         linear_host_direct_at, is_axisymmetric, linear_solver_cudss,
                                         material_follows_state, merged_materials, mirror_feature_issues,
                                         numpy_calls, pyroelectric_params, reports_model_checks, resolved_back_end,
                                         static_permittivity_param)
from ...model.expressions import ExpressionError, is_identifier, referenced_names
from ...model.schema import (FREE_MESH_KINDS, FREQUENCY_RESPONSE_STUDY, STATIONARY_STUDY, TIME_DEPENDENT_STUDY,
                             FeatureType, Issue, Param, PhysicsType, UnsetValue, coupling_writes, resolve_values,
                             solver_backend)
from ...solvers.direct_estimates import (CUDSS_REFACTOR_PHASE, CUDSS_SOLVE_PHASE, factor_device_bytes,
                                         index_map_bytes, mesh_factor_entries, operator_copy_bytes,
                                         refresh_peak_bytes, solve_buffer_bytes, solve_peak_bytes, time_item_labels)
from ...solvers.host_direct import factor_label, host_direct_precision, solver_host_bytes, superlu_bytes_scale
from ...solvers.solve_steps import direct_solve_steps
from ...solvers.sparse_direct import CUDSS_BACK_ENDS, HOST_DIRECT_BACK_ENDS, expected_back_end
from .carrier_models import (ARORA, BAND_EDGES, BAND_MODEL_CHOICES, BOLTZMANN, CAUGHEY_THOMAS, CAUGHEY_THOMAS_SILICON,
                             DEFAULT_REFERENCE_WORK_FUNCTION, DOPING_MOBILITY_MODELS, FERMI_DIRAC, INTRINSIC_DENSITY,
                             MASETTI, STATISTICS_CHOICES, CarrierModels)
from ..circuit_feature import circuit_substep_item
from ..potential.definition_unset import permittivity_unset
from ..potential.pyroelectric import OPTIONAL_PYROELECTRIC_SCHEMA
from .definition_circuit import (AC_FACTOR_PARAM, CIRCUIT_ROUNDS_GUESS, CIRCUIT_SETTINGS, DRIVE_PARAM,
                                 STAGE_ROUNDS_GUESS, VOLTAGE_DRIVEN, circuit_features, circuit_issues,
                                 circuit_iterations, circuit_memory_items, circuit_method_step, driven_terminals,
                                 largest_source_voltage, validate_terminal_drive)
from .definition_contact_velocity import (CONTACT_VELOCITY_PARAMS, CONTACT_VELOCITY_TEXT, follow_contact_velocities,
                                          validate_ohmic_contact)
from .definition_density_gradient import (EQUILIBRIUM_ITERATIONS_GUESS, QUANTUM_COO_PER_FACE, QUANTUM_COO_PER_SITE,
                                          QUANTUM_HOST_ARRAYS, QUANTUM_MASS_PROPERTIES, QUANTUM_SETTINGS,
                                          equilibrium_entries, profile_iterations, quantum_count, quantum_csr_entries,
                                          quantum_issues, quantum_method_step, quantum_model, quantum_numpy_calls)
from .definition_field_generation import (IMPACT_FEATURE, TRAP_TUNNELING_FEATURE, TRAP_TUNNELING_FEATURE_TYPE,
                                          TUNNELING_FEATURE)
from .definition_geiger import (GEIGER_FEATURE, GEIGER_PART, geiger_iterations, geiger_memory, geiger_method_step,
                                geiger_scalar_names, has_geiger_mode)
from .definition_hall import HALL_FEATURE_TYPE
from .definition_illumination import FEATURE as ILLUMINATION_FEATURE
from .definition_illumination import illumination_scalar_names
from .definition_interfaces import THERMIONIC_FEATURE, THERMIONIC_FEATURE_TYPE
from .definition_light_emission import (LIGHT_FEATURE, LIGHT_PROFILE, light_memory_items, light_method_step,
                                        light_numpy_calls, light_scalar_names, photon_columns, photon_solves)
from .definition_pyroelectric import PYROELECTRIC_POLARIZATION_FEATURE
from .definition_quantum_well import QUANTUM_WELL_FEATURE_TYPE, QUANTUM_WELL_FEATURES, well_scalar_names
from .definition_doping_profiles import DOPING_PROFILE, FOLLOWED as FOLLOWED_PROFILE_PARAMS, PROFILE_FEATURE
from .definition_noise import NOISE_FEATURES
from .definition_bulk_traps import (BULK_TRAP_FEATURE, FIELD_RELEASE_COO_PER_FACE, TRAP_NUMPY_CALLS,
                                    bulk_trap_features, releases_by_field, trap_field_items)
from .definition_surface_states import SURFACE_FEATURES, surface_scalar_names
from .definition_surface_mobility import SURFACE_MOBILITY_FEATURE, SURFACE_MOBILITY_FEATURE_TYPE
from .definition_tunneling import (LAGGED_RESOLVES_GUESS, NONLOCAL_TUNNELING_FEATURE, SCHOTTKY_FEATURE_TYPE,
                                   lagged_tunneling, schottky_feature, tunneling_issues)
from .definition_small_signal import (ADMITTANCE_FEATURE, RESPONSE_FEATURE, small_signal_back_end, small_signal_factors,
                                      small_signal_issues,
                                      small_signal_memory_items, small_signal_steps, small_signal_time)
from .definition_transient import (CURRENT_FEATURE, NEWTON_TRANSIENT, PROBE_FEATURE, TRANSIENT_SETTINGS,
                                   constant_waveform, feature_waveform, is_transient, steps_in_time, transient_dt_limit,
                                   transient_issues, transient_iterations, transient_memory_items,
                                   transient_method_step, validate_waveform, waveform_params)
from .drift_diffusion import COMPONENTS
from .renderer import (BULK_TRAP_FIELD_INFOS, QUANTUM_FIELD_INFOS, SEMICONDUCTOR_3D_FIELD_INFOS,
                       SEMICONDUCTOR_FIELD_INFOS, TRIGGER_FIELD_INFOS)
from .solver import (CONTACT_CURRENT_PREFIX, GATE_CHARGE_PREFIX, GENERATION_SLOT, LATTICE_TEMPERATURE_SLOT,
                     OPTIONAL_SEMICONDUCTOR_SCHEMA, SEMICONDUCTOR_PROPERTY_ARRAYS, SEMICONDUCTOR_SCHEMA,
                     THERMAL_SCALARS, DriftDiffusionPhysics, linear_size_issue)
from .definition_stress_effects import STRESS_PROPERTIES, STRESS_SLOT_DOCS, stress_constant_issues
from .solver_fem import FEMDriftDiffusionPhysics, fem_linear_size_issue
from .solver_tet import TetDriftDiffusionPhysics, tet_linear_size_issue
from .stress_effects import OPTIONAL_STRESS_SCHEMA
from .thermal_models import MOBILITY_EXPONENT_ARRAYS, TEMPERATURE_LAW_REQUIRED

DRIFT_DIFFUSION_TYPE_NAME = 'drift_diffusion'
_HELD_FEATURES = frozenset({'ohmic_contact', 'gate', SCHOTTKY_FEATURE_TYPE})
_CONTACT_FEATURES = frozenset({'ohmic_contact', SCHOTTKY_FEATURE_TYPE})   # fix the Fermi level (one is required)
_SYMMETRY_FEATURE = 'symmetry'   # core.mirror.MIRROR_FEATURES['drift_diffusion']: its outer faces are mirror planes
# the type and every feature run on triangle and tetrahedron meshes too (solver_fem.py, solver_tet.py)
_ALL_GRIDS = (TENSOR_MESH, TRIANGLE_MESH, TETRAHEDRON_MESH)


# ---- settings ----
_SETTINGS = (
    geometry_param(
        '2D drift-diffusion per unit z length (contact currents A/m, gate charges C/m)',
        '(r, z) drift-diffusion, every conductance, face and cell volume weighted by 2 pi r: densities and rates keep '
        'their units, contact currents and gate charges (table results, scalar outputs) are whole-ring A and C',
        'contact currents and gate charges are per metre of depth.',
        'Contact currents and gate charges are those of the whole ring, in amperes and coulombs.',
        axis_text='no radial current or D flux'),
    Param('temperature', 'float', 300.0, label='Temperature', unit='K', min=0.0, min_exclusive=True,
          help='Uniform lattice temperature: thermal voltage V_T = k_B T / q (25.85 mV at 300 K) of D = mu V_T and the '
               'Boltzmann statistics. The material values (n_intrinsic, mobilities, densities of states, band gap) are '
               'rescaled from 300 K only with temperature_laws. A heat_semiconductor_temperature coupling replaces it '
               'by the local heat T (absolute kelvin); it then only sets the scaling and the first solve. Without the '
               'coupling: heat T0 is 293.15 K by default, use one parameter for both if they should agree.',
          tip='Temperature of the semiconductor; 300 K is room temperature and the temperature of the library '
              'semiconductor data.\n\n'
              "The material properties follow it only with 'Temperature laws' on. A temperature coupling from a heat "
              'physics replaces it by the computed temperature.'),
    Param('temperature_laws', 'bool', False, label='Temperature laws',
          help='Scale the material values, given at 300 K, to the lattice temperature T (setting temperature, or the '
               'local coupled one): Varshni gap E_g(T) = band_gap - a T^2 / (T + b) + a 300^2 / (300 + b) (varshni_a, '
               'varshni_b), N_c, N_v x (T / 300)^1.5, n_i(T) = n_intrinsic (T / 300)^1.5 exp(E_g(300) / 2 k 300 - '
               'E_g(T) / 2 k T), mobility_n / _p x (T / 300)^-alpha (mobility_n_exponent, mobility_p_exponent; also '
               'the 300 K caughey_thomas doping mobility; arora and masetti have their own). band_edges: half of the '
               'gap shift to each band edge, chi(T) = chi + (E_g(300) - E_g(T)) / 2; intrinsic_density: about the '
               'intrinsic level. Every semiconductor material must set band_gap and the four coefficients (error, no '
               'silicon default). NOT scaled: lifetimes, radiative and Auger coefficients, saturation velocities, '
               'tunnelling parameters, eps_dc. False: every value is used as given at any temperature.',
          tip='Lets the band gap, the intrinsic carrier density and the mobilities of the materials change with the '
              'temperature; needed for self-heating. Each semiconductor material then needs its band gap, the two '
              'Varshni coefficients and the two mobility exponents.'),
    Param('tolerance', 'float', 1e-8, label='Newton tolerance', unit='1', min=0.0, min_exclusive=True,
          help='Newton stops when the largest potential update <= tolerance * V_T and the largest carrier update '
               '|dn| / (n + min(n_i, n0)) (holes alike; n0 the charge-neutral density, so a minority carrier far '
               'below n_i converges relative to its own level) <= tolerance. 1e-8 suits float64.',
          tip='How accurately each solve is converged, as a relative change; keep 1e-8.'),
    Param('max_iterations', 'int', 50, label='Newton iteration limit', min=1,
          help='Newton iterations per continuation step (and the equilibrium start); a step that does not converge '
               'is halved, down to 1/64, then the run fails.',
          tip='Largest number of Newton iterations per voltage step; a step that does not converge is retried with '
              'half the voltage change.'),
    Param('max_bias_step', 'float', 0.1, label='Largest bias step', unit='V', min=0.0, min_exclusive=True,
          help='Largest change of any contact or gate voltage per continuation step; about 4 V_T keeps Newton safe '
               'for forward-biased junctions. Insulators at high voltage (injection, traps): 1 V and more works and '
               'saves steps.',
          tip='The applied voltages are raised in steps no larger than this; smaller steps are slower but safer.'),
    Param('statistics', 'choice', BOLTZMANN, label='Carrier statistics', choices=STATISTICS_CHOICES,
          choice_labels=((BOLTZMANN, 'Maxwell-Boltzmann'), (FERMI_DIRAC, 'Fermi-Dirac')),
          help="'boltzmann': n = N_c exp(eta_n) (homojunction band model without incomplete ionisation: n = n_i "
               "exp((psi - phi_n) / V_T), no density of states needed). 'fermi_dirac': n = N_c F_1/2(eta_n), p = N_v "
               'F_1/2(eta_p) (degenerate doping, > ~1e25 1/m^3 in silicon); the Scharfetter-Gummel currents carry the '
               'degeneracy factor in the drift term (generalised Einstein relation D / mu = V_T F_1/2 / F_-1/2), '
               'recombination vanishes at n p = n_i^2 gamma_n gamma_p, contacts sit at Fermi-Dirac neutrality. Needs '
               'dos_conduction and dos_valence in every semiconductor material. F_1/2: tabulated to ~1e-10 relative '
               '(carrier_models / fermi_dirac.py).',
          tip='How the electron and hole densities follow the Fermi level. Maxwell-Boltzmann is right for moderate '
              'doping; Fermi-Dirac is needed for heavily doped (degenerate) regions and needs the effective densities '
              'of states of the materials.'),
    Param('incomplete_ionization', 'bool', False, label='Incomplete ionisation',
          help='Ionised dopants N_D+ = N_D / (1 + g_D exp((E_Fn - E_c + dE_D) / kT)), N_A- = N_A / (1 + g_A exp((E_v - '
               'E_Fp + dE_A) / kT)) in the space charge (Poisson, contacts, equilibrium) instead of N_D, N_A; dE = '
               'donor_ionization_energy / acceptor_ionization_energy (E_c - E_D, E_A - E_v [eV]), g = donor_degeneracy '
               '(default 2) / acceptor_degeneracy (default 4). Needs the densities of states and both energies in every '
               'semiconductor material. Freeze-out at low temperature and the ~10 % un-ionised dopants of silicon at '
               '1e24 1/m^3 follow; no impurity-band (Mott) transition: above ~3e24 1/m^3 (P in Si) it overestimates the '
               'neutral fraction.',
          tip='Only part of the dopant atoms give up their electron or hole at room temperature, less at low '
              'temperature. Needs the dopant ionisation energies of the materials.'),
    Param('band_model', 'choice', INTRINSIC_DENSITY, label='Band model', choices=BAND_MODEL_CHOICES,
          choice_labels=((INTRINSIC_DENSITY, 'Intrinsic density (homojunctions)'),
                         (BAND_EDGES, 'Band edges (heterojunctions)')),
          help="'intrinsic_density': bands placed by n_i (and N_c, N_v where the statistics read them) about the "
               "intrinsic level -q psi; a step in n_i shifts both bands by +-(V_T / 2) ln(ratio). 'band_edges': "
               'E_c = E_vac - chi, E_v = E_c - E_g with the vacuum level E_vac = -q psi + reference_work_function, from '
               'the materials electron_affinity chi, band_gap E_g, dos_conduction N_c and dos_valence N_v (n_i = sqrt(N_c '
               'N_v) exp(-E_g / 2 kT) replaces n_intrinsic, which still marks the semiconductor): heterojunctions as '
               'graded bands over the face between two materials (Scharfetter-Gummel band offsets: continuous '
               'quasi-Fermi levels; resolve a spike with a fine mesh, or add the thermionic_emission feature for an '
               'abrupt barrier). Gate work_function_difference is then gate work function - reference_work_function.',
          tip='How the band edges are placed. Choose band edges for heterostructures of different materials (electron '
              'affinity, band gap and densities of states per material).'),
    Param('reference_work_function', 'float', DEFAULT_REFERENCE_WORK_FUNCTION, label='Reference work function',
          unit='eV', visible_if=(('band_model', (BAND_EDGES,)),),
          help='W_ref [eV]: vacuum level - (-q psi), so V = 0 is the energy W_ref below vacuum. Default 4.61 = the '
               'intrinsic work function of silicon (chi 4.05 + E_g / 2 + (V_T / 2) ln(N_c / N_v)): with it V keeps the '
               'intrinsic-level meaning of the intrinsic_density model in silicon. Shifts V only (not currents).',
          tip='Energy below the vacuum level that the zero of the potential refers to; the default makes zero the '
              'intrinsic level of silicon.'),
) + QUANTUM_SETTINGS + TRANSIENT_SETTINGS + CIRCUIT_SETTINGS


# ---- material vocabulary ----
def _permittivity_property(name, label, help_text='', tip=''):
    """eps_dc or a diagonal component of it (definition_helpers.static_permittivity_param)."""
    return static_permittivity_param(name, label, SEMICONDUCTOR_PROPERTY_ARRAYS[name], help_text, tip)


def _material_property(name, label, unit, minimum=None, help_text='', tip='', min_exclusive=False):
    """Field- / state-dependent drift-diffusion material property (default None: unset properties are never written)."""
    return Param(name, 'float', None, label=label, unit=unit, min=minimum, min_exclusive=min_exclusive,
                 help=help_text, tip=tip, optional=True, field_dependent=True, state_dependent=True,
                 expands_to=SEMICONDUCTOR_PROPERTY_ARRAYS[name])


_EPS_DC_TIP = ('Relative permittivity for static fields; empty means vacuum, 1.\n\n'
               'Often far above the optical value: silica 3.9 against 2.1, silicon 11.7.')
_MATERIAL_PROPERTIES = (
    _permittivity_property('eps_dc', 'Static relative permittivity',
                           'Sets eps_dc_xx, eps_dc_yy and eps_dc_zz (component entries override it; zz read only in 3D '
                           'models); unset = 1. Silicon 11.7, silica 3.9.',
                           tip=_EPS_DC_TIP),
    _permittivity_property('eps_dc_xx', 'Static relative permittivity along x',
                           'Overrides eps_dc for this axis.',
                           tip="Static relative permittivity along x; replaces 'Static relative permittivity' there."),
    _permittivity_property('eps_dc_yy', 'Static relative permittivity along y',
                           'Overrides eps_dc for this axis.',
                           tip="Static relative permittivity along y; replaces 'Static relative permittivity' there."),
    _permittivity_property('eps_dc_zz', 'Static relative permittivity along z',
                           'Overrides eps_dc for this axis (3D models; 2D ignores it).',
                           tip="Static relative permittivity along z, used only in 3D models. Replaces 'Static "
                               "relative permittivity' for this direction."),
    _material_property('n_intrinsic', 'Intrinsic carrier density', '1/m^3', 0.0,
                       'n_i: cells with n_i > 0 are semiconductor, the rest insulators (Poisson only). Silicon 1.0e16 '
                       'at 300 K (1e10 cm^-3), GaAs 2.1e12, germanium 2.0e19. band_model intrinsic_density: where n_i '
                       'varies (another material, an expression of heat_T) the face currents see the band offsets +-V_T '
                       'ln(n_i ratio), split equally between the bands (with N_c, N_v: placed by them), so equilibrium '
                       'carries no current; heterojunction offsets need band_model band_edges, where the value only '
                       'marks the semiconductor (n_i = sqrt(N_c N_v) exp(-E_g / 2 kT) replaces it). Insulators, polymers '
                       'and wide-gap crystals that should carry injected or trapped charge: give a small n_i > 0 (1e-20 '
                       'works as well as 1e6: what flows comes from contacts, doping, traps and light), or band_edges '
                       'with their gap and any n_i > 0. Values below 1.2e-38 '
                       'underflow the float32 material grid (validation error): use band_edges there.',
                       tip='Density of free electrons in the pure material; a value above zero makes the material a '
                           'semiconductor.\n\nSilicon about 1e16 per cubic metre. For an insulator that should carry '
                           'injected or trapped charge take a tiny value, such as 1e-20; zero carries no charge.'),
    _material_property('mobility_n', 'Electron mobility', 'm^2/(V s)', 0.0,
                       'Low-field value; the features doping_dependent_mobility (replaces it) and field_dependent_mobility '
                       '(saturates it), or an expression. Lightly doped silicon 0.135 '
                       '(1350 cm^2/Vs), at 1e24 1/m^3 ~0.03.',
                       tip='How easily electrons drift in an electric field; silicon about 0.135.'),
    _material_property('mobility_p', 'Hole mobility', 'm^2/(V s)', 0.0,
                       'As mobility_n. Lightly doped silicon 0.048 (480 cm^2/Vs).',
                       tip='How easily holes drift in an electric field; silicon about 0.048.'),
    _material_property('lifetime', 'Carrier lifetime', 's', 0.0,
                       'SRH lifetime (mid-gap trap) of both carriers: sets lifetime_n and lifetime_p; unset = 1e-6 s. '
                       'Silicon 1e-9 (heavily doped) .. 1e-3 (float zone). Recombination without charge: traps that '
                       'hold charge are the features bulk_traps (volume) and interface_traps (surfaces); they add to it, '
                       'so set a long lifetime where they stand for the same defects.',
                       tip='Average time before a free electron and hole recombine through defects; 1 microsecond '
                           "when empty.\n\nIt only removes carriers. For defects that also keep charge, add 'Bulk traps' "
                           'and set a long lifetime.', min_exclusive=True),
    _material_property('lifetime_n', 'Electron lifetime', 's', 0.0,
                       'Overrides lifetime for this carrier.',
                       tip="Recombination lifetime of electrons; replaces 'Carrier lifetime'.", min_exclusive=True),
    _material_property('lifetime_p', 'Hole lifetime', 's', 0.0,
                       'Overrides lifetime for this carrier.',
                       tip="Recombination lifetime of holes; replaces 'Carrier lifetime'.", min_exclusive=True),
    _material_property('radiative_recombination', 'Radiative recombination coefficient', 'm^3/s', 0.0,
                       'B of R_rad = B (n p - n_i^2); unset = 0. Silicon 1.1e-20, GaAs 7.2e-16.',
                       tip='Strength of direct (light-emitting) recombination; tiny in silicon, large in gallium '
                           'arsenide.'),
    # carrier-model properties (optional arrays: allocated only when a material sets them; the settings statistics,
    # incomplete_ionization and band_model say which ones every semiconductor material needs)
    _material_property('dos_conduction', 'Conduction band effective density of states', '1/m^3', 0.0,
                       'N_c: read by Fermi-Dirac statistics, incomplete ionisation and the band_edges model. Silicon '
                       '2.86e25 at 300 K (2.86e19 cm^-3), GaAs 4.7e23, germanium 1.04e25. The 300 K value: scaled '
                       'by (T / 300)^1.5 with the setting temperature_laws, else used as given; a coupled lattice '
                       'temperature needs it in every model (thermopower).',
                       tip='Effective number of conduction-band states per cubic metre; silicon about 2.9e25.',
                       min_exclusive=True),
    _material_property('dos_valence', 'Valence band effective density of states', '1/m^3', 0.0,
                       'N_v, as dos_conduction. Silicon 3.10e25 (Green 1990: 3.1e19 cm^-3), GaAs 9.0e24, germanium '
                       '6.0e24.',
                       tip='Effective number of valence-band states per cubic metre; silicon about 3.1e25.',
                       min_exclusive=True),
    _material_property('electron_affinity', 'Electron affinity', 'eV', None,
                       'chi: vacuum level - conduction band edge (band_model band_edges). Silicon 4.05, GaAs 4.07, '
                       'Al0.3Ga0.7As ~3.74, germanium 4.0.',
                       tip='Energy from the conduction band edge up to the vacuum level; silicon 4.05 eV.'),
    _material_property('band_gap', 'Band gap', 'eV', 0.0,
                       'E_g = E_c - E_v (band_model band_edges, temperature_laws). Silicon 1.124 at 300 K, GaAs 1.424, '
                       'Al0.3Ga0.7As ~1.80, germanium 0.66. The 300 K value: follows the Varshni law with the setting '
                       'temperature_laws, else used as given.',
                       tip='Energy gap between the valence and the conduction band; silicon 1.12 eV.',
                       min_exclusive=True),
    _material_property('donor_ionization_energy', 'Donor ionisation energy', 'eV', 0.0,
                       'dE_D = E_c - E_D of incomplete_ionization. Silicon: P 0.045, As 0.054, Sb 0.039; GaAs: Si '
                       '0.0058.',
                       tip='Energy that frees the electron of a donor atom; phosphorus in silicon 0.045 eV.'),
    _material_property('acceptor_ionization_energy', 'Acceptor ionisation energy', 'eV', 0.0,
                       'dE_A = E_A - E_v of incomplete_ionization. Silicon: B 0.045, Al 0.057, Ga 0.065; GaAs: C '
                       '0.026.',
                       tip='Energy that frees the hole of an acceptor atom; boron in silicon 0.045 eV.'),
    _material_property('donor_degeneracy', 'Donor degeneracy factor', '1', 0.0,
                       'g_D of incomplete_ionization; unset = 2 (spin).',
                       tip='Ground-state degeneracy of a donor; 2 when empty.', min_exclusive=True),
    _material_property('acceptor_degeneracy', 'Acceptor degeneracy factor', '1', 0.0,
                       'g_A of incomplete_ionization; unset = 4 (spin and the two degenerate valence bands).',
                       tip='Ground-state degeneracy of an acceptor; 4 when empty.', min_exclusive=True),
    # temperature_laws coefficients (thermal_models)
    _material_property('varshni_a', 'Varshni coefficient a', 'eV/K', 0.0,
                       'a of E_g(T) = E_g(0) - a T^2 / (T + b), read by temperature_laws as a shift from the 300 K '
                       'band_gap. Silicon 4.73e-4, GaAs 5.405e-4, germanium 4.77e-4.',
                       tip='How strongly the band gap shrinks when the material warms up; silicon 4.73e-4 eV/K.'),
    _material_property('varshni_b', 'Varshni coefficient b', 'K', 0.0,
                       'b of the Varshni band gap (varshni_a). Silicon 636, GaAs 204, germanium 235.',
                       tip='Temperature scale of the band-gap shrinkage; silicon 636 K.', min_exclusive=True),
    _material_property('mobility_n_exponent', 'Electron mobility temperature exponent', '1', 0.0,
                       'alpha of mobility_n (T / 300 K)^-alpha (temperature_laws; lattice scattering). Lightly doped '
                       'silicon ~2.4; doping lowers it (doping_dependent_mobility arora has its own dependence).',
                       tip='How fast the electron mobility falls when the material warms up; 2.4 for pure silicon, 0 '
                           'keeps it constant.'),
    _material_property('mobility_p_exponent', 'Hole mobility temperature exponent', '1', 0.0,
                       'As mobility_n_exponent for mobility_p. Lightly doped silicon ~2.2.',
                       tip='How fast the hole mobility falls when the material warms up; 2.2 for pure silicon.'),
) + tuple(_material_property(name, label, '1', 0.0, text, tip=tip, min_exclusive=True)   # quantum_correction
          for name, label, text, tip in QUANTUM_MASS_PROPERTIES) + tuple(
    _material_property(name, label, unit, help_text=text, tip=tip)   # coupling solid_semiconductor_stress
    for name, label, unit, text, tip in STRESS_PROPERTIES) + pyroelectric_params()   # pyroelectric_polarization


# ---- feature callbacks (worker thread, GPU) ----
def _apply_doping(ctx, solver, feature_spec, values, selection):
    """Net doping on the selected cells; uniform parameter values follow a reused sweep build (set_doping, cold
    start)."""
    mask = ctx.domain_mask(selection.entities)
    handle = solver.add_doping(mask, ctx.eval_field(values['donors'], mask=mask),
                               ctx.eval_field(values['acceptors'], mask=mask))
    ctx.follow_parameters(feature_spec.params, values, ('donors', 'acceptors'),
                          lambda donors, acceptors: solver.set_doping(handle, donors, acceptors), solver,
                          f"feature '{feature_spec.name}'")
    return None


def _apply_auger(ctx, solver, feature_spec, values, selection):
    solver.set_auger_recombination(ctx.domain_mask(selection.entities), values['electron_coefficient'],
                                   values['hole_coefficient'])
    return None


def _apply_doping_mobility(ctx, solver, feature_spec, values, selection):
    """doping_dependent_mobility: the model (caughey_thomas with its parameters) on the selected cells."""
    electron = hole = None
    if values['model'] == CAUGHEY_THOMAS:
        electron = tuple(float(values[f'{name}_n']) for name in _CAUGHEY_THOMAS_PARAMS)
        hole = tuple(float(values[f'{name}_p']) for name in _CAUGHEY_THOMAS_PARAMS)
    solver.set_doping_mobility(ctx.domain_mask(selection.entities), values['model'], electron, hole)
    return None


def _apply_field_mobility(ctx, solver, feature_spec, values, selection):
    solver.set_field_mobility(ctx.domain_mask(selection.entities), values['saturation_velocity_n'],
                              values['saturation_velocity_p'], values['beta_n'], values['beta_p'])
    return None


def _apply_generation(ctx, solver, feature_spec, values, selection):
    """The rate x time_factor shaped by its waveform (definition_transient.feature_waveform)."""
    mask = ctx.domain_mask(selection.entities)
    waveform, factor = feature_waveform(ctx, values, 'time_factor')
    solver.add_generation(mask, ctx.eval_field(values['rate'], mask=mask),
                          waveform if waveform is not None else constant_waveform(factor), values['ac_factor'])
    return None


def _apply_contact(ctx, solver, feature_spec, values, selection):
    waveform, voltage = feature_waveform(ctx, values, 'voltage')
    region = solver.add_ohmic_contact(feature_spec.name, ctx.domain_mask(selection.entities), voltage,
                                      values['ac_voltage'], waveform, values['drive'] == 'circuit',
                                      values['velocity_n'], values['velocity_p'])
    if values['drive'] != 'circuit':
        ctx.follow_parameters(feature_spec.params, values, ('voltage',),
                              lambda voltage: solver.set_contact_voltage(region, voltage), solver,
                              f"feature '{feature_spec.name}'")
    follow_contact_velocities(ctx, solver, feature_spec, values, region)
    return region


def _apply_gate(ctx, solver, feature_spec, values, selection):
    waveform, voltage = feature_waveform(ctx, values, 'voltage')
    region = solver.add_gate(feature_spec.name, ctx.domain_mask(selection.entities), voltage,
                             values['work_function_difference'], values['ac_voltage'], waveform,
                             values['drive'] == 'circuit')
    if values['drive'] != 'circuit':
        ctx.follow_parameters(feature_spec.params, values, ('voltage',),
                              lambda voltage: solver.set_gate_voltage(region, voltage), solver,
                              f"feature '{feature_spec.name}'")
    return region


def _contact_result(session, solver, region, feature_spec, options):
    electron, hole = solver.contact_currents(region)
    current = electron + hole
    unit = solver.current_unit
    voltage = solver.contact_voltage(region)
    # current_error, current_gross (the drift + diffusion magnitudes at the contact): of model.conservation
    return {'kind': 'table', 'columns': ['feature', 'voltage', 'current', 'electron_current', 'hole_current'],
            'units': ['', 'V', unit, unit, unit], 'rows': [[region.name, voltage, current, electron, hole]],
            'voltage': voltage, 'current': current, 'electron_current': electron, 'hole_current': hole,
            'current_gross': solver.contact_current_gross(region), 'current_error': solver.contact_current_error(region)}


def _gate_result(session, solver, region, feature_spec, options):
    charge = solver.gate_charge(region)
    voltage = solver.gate_voltage(region)
    return {'kind': 'table', 'columns': ['feature', 'voltage', 'charge'], 'units': ['', 'V', solver.charge_unit],
            'rows': [[region.name, voltage, charge]], 'voltage': voltage, 'charge': charge}


# ---- scalar outputs (E5) ----
_SCALAR_PREFIXES = {'ohmic_contact': CONTACT_CURRENT_PREFIX, 'gate': GATE_CHARGE_PREFIX,
                    SCHOTTKY_FEATURE_TYPE: CONTACT_CURRENT_PREFIX}


def _scalar_outputs(settings_values, physics_spec):
    """current_<contact> per enabled ohmic_contact, charge_<gate> per enabled gate (DriftDiffusionPhysics.scalars);
    invalid or repeated feature names are skipped (validation reports them at the feature)."""
    names, seen = [], set()
    for feature in physics_spec.features:
        prefix = _SCALAR_PREFIXES.get(feature.type)
        if prefix is None or not feature.enabled or not is_identifier(feature.name) or feature.name in seen:
            continue
        seen.add(feature.name)
        names.append(f'{prefix}{feature.name}')
    if settings_values.get('temperature_laws'):
        names.extend(THERMAL_SCALARS)
    names.extend(light_scalar_names(physics_spec))
    names.extend(well_scalar_names(physics_spec))
    names.extend(surface_scalar_names(physics_spec))
    names.extend(geiger_scalar_names(physics_spec))
    names.extend(illumination_scalar_names(physics_spec))
    return tuple(names)


_SCALAR_OUTPUTS_HELP = (
    'current_<contact> (A/m) per enabled ohmic_contact: its total current of the last solve, as its table result; '
    "charge_<gate> (C/m) per enabled gate: its free charge, as its table result; geometry 'axisymmetric': whole-ring "
    'A and C. Under a mirror plane of the model (a symmetry feature of any physics, an EM bc_<face> symmetric / '
    "antisymmetric) the unfolded structure's: x 2 per mirror plane the contact's or gate's held cells reach. With "
    'temperature_laws also lattice_temperature_max (K, hottest semiconductor cell of the '
    'last solve), dissipated_power (W/m; W when axisymmetric or 3D: Joule + recombination heat, radiative included, '
    'integrated over the semiconductor; without the light a light_emission sends out) and terminal_power (the sum of I '
    'V over the contacts; time_stepping transient: displacement currents and gates included, the difference is what '
    'the carriers and the field store): equal in steady state (energy balance; light makes up the difference), x 2 per '
    'mirror plane. With a light_emission feature '
    'light_power_<feature> (W, output over the device length; laser and LED, also an amplifier with travelling light), '
    'modal_gain_<feature> (1/m; laser and '
    'amplifier), quantum_efficiency_<feature> (q x emitted photons / injected current) and, with travelling light, '
    'amplifier_gain_<feature> (output / input power). With a quantum_well feature transition_energy_<feature> (eV), '
    'transition_wavelength_<feature> (m) and transparency_density_<feature> (1/m^3 of the wells). '
    'With a surface_recombination feature surface_current_<feature> (q x pairs recombining per second, A/m), with '
    'interface_traps trapped_charge_<feature> (C/m) and trap_current_<feature> (q x electrons captured per second, '
    'A/m), with bulk_traps the same two (trapped_charge_<feature> also in C/m; axisymmetric and 3D: C and A): the '
    'whole device, x 2 per mirror plane. With a geiger_mode feature the columns of its table, '
    'ionization_integral_<feature>, trigger_probability_<feature>, dark_count_rate_<feature> (1/s; planar 2D 1/(s m)), '
    'light_count_rate_<feature>, detection_probability_<feature> and, with a terminal, breakdown_voltage_<feature> '
    '(V). With an illumination feature the columns of its table, per lit area at time factor 1: '
    'absorbed_current_density_<feature> (A/m^2, the largest possible photocurrent), generated_current_density_<feature>, '
    'incident_power_density_<feature> (W/m^2), reflected_share_<feature> and transmitted_share_<feature>. Example '
    'derived value {"name": "I_anode", "expression": "semiconductor_current_anode"}; a sweep of a contact voltage '
    'gives the I-V curve (with reuse_build each point continues from the previous state).')


# ---- validation (CPU only) ----
def _material_issues(vctx, physics_spec, path):
    """Model-wide (first drift_diffusion physics): error when no material sets n_intrinsic > 0; warning per
    semiconductor material without any mobility."""
    if not reports_model_checks(vctx, physics_spec, DRIFT_DIFFUSION_TYPE_NAME):
        return []
    issues, any_semiconductor = [], False
    for material, properties, _ in merged_materials(vctx):
        if properties is None:   # reported at the material
            any_semiconductor = True
            continue
        if not evaluates_to(properties.get('n_intrinsic'), vctx.parameters, lambda value: value > 0.0):
            continue
        if evaluates_to(properties.get('n_intrinsic'), vctx.parameters, lambda value: value < _FLOAT32_SMALLEST):
            issues.append(Issue('error', ('material', material.name),
                                f"material '{material.name}': n_intrinsic below {_FLOAT32_SMALLEST:.3g} 1/m^3 "
                                'underflows the float32 material grid (the cells would become insulators): use '
                                "band_model 'band_edges', which computes it from the gap, with any n_intrinsic > 0"))
        any_semiconductor = any_semiconductor or bool(material.selection)
        if not any(evaluates_to(properties.get(name), vctx.parameters, lambda value: value > 0.0)
                   for name in ('mobility_n', 'mobility_p')):
            issues.append(Issue('warning', ('material', material.name),
                                f"material '{material.name}' sets n_intrinsic but no mobility_n / mobility_p: its "
                                'carriers cannot move (no current), only recombine'))
    if not any_semiconductor:
        issues.append(Issue('error', path, 'no selected material sets n_intrinsic > 0: assign a semiconductor '
                                           '(e.g. library silicon) to the domain'))
    return issues


def _interface_issues(physics_spec, settings_values, path):
    """thermionic_emission needs band_model band_edges (the offsets and densities of states of each material)."""
    if settings_values['band_model'] == BAND_EDGES or not any(
            feature.enabled and feature.type == THERMIONIC_FEATURE_TYPE for feature in physics_spec.features):
        return []
    return [Issue('error', path, "thermionic_emission needs the setting band_model 'band_edges' (the band offsets and "
                                 'N_c / N_v of each material set the barrier and the Richardson velocity)')]


def _carrier_model_issues(vctx, settings_values, path):
    """Error per semiconductor material (n_intrinsic > 0) that leaves a property the carrier models read unset
    (CarrierModels.required_arrays: the optional arrays would hold their defaults there)."""
    try:
        required = _carrier_models(settings_values).required_arrays()
    except ValueError as error:
        return [Issue('error', path, str(error))]
    if not required:
        return []
    issues = []
    for material, properties, _ in merged_materials(vctx):
        if properties is None or not evaluates_to(properties.get('n_intrinsic'), vctx.parameters,
                                                  lambda value: value > 0.0):
            continue
        missing = [name for name in required if properties.get(name) is None]
        if missing:
            issues.append(Issue('error', ('material', material.name),
                                f"material '{material.name}' is a semiconductor but sets no {', '.join(missing)}: the "
                                f"drift_diffusion settings (statistics {settings_values['statistics']}, "
                                f"incomplete_ionization {settings_values['incomplete_ionization']}, band_model "
                                f"{settings_values['band_model']}) read them in every semiconductor cell"))
    return issues


def lattice_temperature_couplings(vctx, physics_name) -> list:
    """The enabled couplings that write the lattice_temperature slot of a drift_diffusion physics."""
    return [coupling for coupling in vctx.spec.couplings if coupling.enabled and coupling.target == physics_name
            and LATTICE_TEMPERATURE_SLOT in coupling_writes(vctx, coupling)]


# material properties temperature_laws scales (an expression of the temperature would apply the law twice)
_SCALED_PROPERTIES = ('n_intrinsic', 'mobility_n', 'mobility_p', 'dos_conduction', 'dos_valence', 'band_gap',
                      'electron_affinity')
_UNIFORM_TEMPERATURE_FEATURES = (NONLOCAL_TUNNELING_FEATURE.name, QUANTUM_WELL_FEATURE_TYPE)


def _temperature_issues(vctx, physics_spec, settings_values, path):
    """temperature_laws and the coupled lattice temperature: errors for a semiconductor material without the law
    coefficients (with the coupling also N_c, N_v), for a scaled property that is itself an expression of a temperature,
    and for a coupled temperature without the laws or beside a feature of one uniform temperature
    (_inject_lattice_temperature / _checked_lattice_temperature raise the same)."""
    laws = bool(settings_values['temperature_laws'])
    couplings = lattice_temperature_couplings(vctx, physics_spec.name)
    issues = []
    if couplings:
        coupling_path = ('coupling', couplings[0].name)
        if not laws:
            issues.append(Issue('error', coupling_path,
                                f"'{physics_spec.name}' gets a local lattice temperature but its setting "
                                'temperature_laws is off: the intrinsic density, band gap and mobilities would keep '
                                'their 300 K values; turn temperature_laws on'))
        uniform = sorted({feature.type for feature in physics_spec.features
                          if feature.enabled and feature.type in _UNIFORM_TEMPERATURE_FEATURES})
        if uniform:
            issues.append(Issue('error', coupling_path,
                                f"{', '.join(uniform)} of '{physics_spec.name}' takes one uniform temperature and "
                                'cannot follow a coupled lattice temperature; disable them or the coupling'))
    if not laws:
        return issues
    required = TEMPERATURE_LAW_REQUIRED + (('dos_conduction', 'dos_valence') if couplings else ())
    temperatures = {f'{physics.name}_T' for physics in vctx.spec.physics}
    for material, properties, _ in merged_materials(vctx):
        if properties is None or not evaluates_to(properties.get('n_intrinsic'), vctx.parameters,
                                                  lambda value: value > 0.0):
            continue
        material_path = ('material', material.name)
        missing = [name for name in required if properties.get(name) is None]
        if missing:
            issues.append(Issue('error', material_path,
                                f"material '{material.name}' is a semiconductor but sets no {', '.join(missing)}: "
                                f"temperature_laws of '{physics_spec.name}' reads them (no default is assumed; a "
                                'mobility exponent of 0 keeps the mobility constant)'))
        twice = []
        for name in _SCALED_PROPERTIES + MOBILITY_EXPONENT_ARRAYS:
            try:
                if (isinstance(properties.get(name), str)
                        and not referenced_names(properties[name]).isdisjoint(temperatures)):
                    twice.append(name)
            except ExpressionError:   # reported at the material
                continue
        if twice:
            issues.append(Issue('error', material_path,
                                f"material '{material.name}' sets {', '.join(twice)} as an expression of a temperature "
                                'and temperature_laws scales it again: give the 300 K value as a number, or turn '
                                'temperature_laws off'))
    return issues


def _linear_solver_issues(vctx, physics_spec, settings_values, path):
    """The back end's size limit on the window system (3 unknowns, + the quantum potentials; scipy availability:
    the sparse_direct node, or Automatic falling back to cusolver_qr)."""
    solvers, mesh = vctx.solvers(physics_spec), vctx.mesh
    if mesh is None or resolved_back_end(solvers) is None:
        return []
    components = COMPONENTS + (quantum_count(physics_spec) if mesh.kind not in FREE_MESH_KINDS else 0)
    sites = int(mesh.n_nodes) if mesh.kind in FREE_MESH_KINDS else math.prod(mesh.window_axis_cells)
    back_end = expected_back_end(solvers['linear'].values, solver_backend(vctx.spec), components * sites)
    if mesh.kind == TRIANGLE_MESH:   # nodal box method: 3 unknowns per P1 node, no cusolver_qr
        issue = fem_linear_size_issue(back_end, mesh.n_nodes)
        return [] if issue is None else [Issue(issue[0], path, issue[1])]
    if mesh.kind == TETRAHEDRON_MESH:   # the same in 3D (the n^(4/3) host rule)
        issue = tet_linear_size_issue(back_end, mesh.n_nodes)
        return [] if issue is None else [Issue(issue[0], path, issue[1])]
    issue = linear_size_issue(back_end, *mesh.window_axis_cells,   # 3D: (wx, wy, wz)
                              components=components)
    return [] if issue is None else [Issue(issue[0], path, issue[1])]


def _three_d_issues(vctx, physics_spec, settings_values, path):
    """Rules of a 3D model (DriftDiffusionSystem3D on a tensor mesh, TetDriftDiffusionSystem on tetrahedra): geometry
    planar; on tetrahedra no coupling (the EM transforms take tensor grids and triangles only; self-heating is untested
    there)."""
    issues = []
    if is_axisymmetric(settings_values):
        issues.append(Issue('error', path, "drift_diffusion in a 3D model is Cartesian: use geometry 'planar' (an "
                                           'axisymmetric (r, z) solve is a 2D model)'))
    mesh = vctx.mesh
    if mesh is not None and mesh.kind == TETRAHEDRON_MESH:
        for coupling in vctx.spec.couplings:
            if coupling.enabled and physics_spec.name in (coupling.source, coupling.target):
                issues.append(Issue('error', ('coupling', coupling.name),
                                    f"coupling '{coupling.name}' ({coupling.type}): drift_diffusion on tetrahedra has "
                                    'no couplings yet; use a tensor mesh'))
    return issues


def _validate_symmetry(vctx, physics_spec, feature_spec, values):
    """symmetry: the shared mirror-feature rules (definition_helpers.mirror_feature_issues: Cartesian domain, not the
    axisymmetric x_lo axis, EM partners mirror the face). drift_diffusion has no other face feature, so nothing can
    conflict on the face; contacts / gates / doping / generation reaching it are mirrored with it."""
    return mirror_feature_issues(vctx, physics_spec, feature_spec, _SETTINGS)


def _transient_lagged_issues(vctx, physics_spec, settings_values, path):
    """Error for time_stepping 'transient' in a time_dependent study with a lagged term (surface_mobility's normal
    field, non-local band-to-band tunnelling, Schottky thermionic-field factors): the transient stages
    call the Newton directly, so the lagged terms would stay frozen at the start state (transient.TransientIntegrator
    raises the same at its start)."""
    if not is_transient(settings_values, vctx.study_type):
        return []
    lagged = sorted({feature.type for feature in physics_spec.features
                     if feature.enabled and feature.type == SURFACE_MOBILITY_FEATURE_TYPE})
    if lagged_tunneling(physics_spec):
        lagged.append('lagged tunnelling (nonlocal_band_to_band_tunneling, schottky_contact tunneling_mass)')
    if not lagged:
        return []
    return [Issue('error', path, "time_stepping 'transient' does not update lagged terms per time step: "
                                 f"{', '.join(lagged)} would stay frozen at the start state; use time_stepping "
                                 "'quasi_static' or disable them")]


def _validate_physics(vctx, physics_spec, settings_values):
    path = ('physics', physics_spec.name)
    issues = []
    if not any(feature.enabled and feature.type in _CONTACT_FEATURES for feature in physics_spec.features):
        issues.append(Issue('error', path, 'drift-diffusion needs at least one ohmic_contact or schottky_contact: it '
                                           'fixes the Fermi level (a semiconductor without a contact has no unique '
                                           'steady state)'))
    issues.extend(_linear_solver_issues(vctx, physics_spec, settings_values, path))
    issues.extend(held_object_conflicts(vctx, physics_spec, _HELD_FEATURES, frozenset(), path))
    issues.extend(_material_issues(vctx, physics_spec, path))
    issues.extend(_carrier_model_issues(vctx, settings_values, path))
    issues.extend(_interface_issues(physics_spec, settings_values, path))
    issues.extend(quantum_issues(vctx, physics_spec, settings_values, path,
                                 lattice_temperature_couplings(vctx, physics_spec.name)))
    issues.extend(_temperature_issues(vctx, physics_spec, settings_values, path))
    issues.extend(tunneling_issues(vctx, physics_spec, settings_values, path, BAND_EDGES))
    issues.extend(small_signal_issues(vctx, physics_spec, path))
    issues.extend(transient_issues(vctx, physics_spec, settings_values, path))
    issues.extend(_transient_lagged_issues(vctx, physics_spec, settings_values, path))
    issues.extend(circuit_issues(vctx, physics_spec, settings_values, path))
    if reports_model_checks(vctx, physics_spec, DRIFT_DIFFUSION_TYPE_NAME):
        issues.extend(stress_constant_issues(vctx, path))
    if vctx.spec.is_3d:
        issues.extend(_three_d_issues(vctx, physics_spec, settings_values, path))
    elif is_axisymmetric(settings_values):
        issues.extend(axisymmetric_issues(vctx, physics_spec, path, 'drift_diffusion'))
    return issues


# ---- factory callbacks ----
def _carrier_models(values) -> CarrierModels:
    """carrier_models.CarrierModels of the resolved settings."""
    return CarrierModels(values['statistics'], bool(values['incomplete_ionization']), values['band_model'],
                         float(values['reference_work_function']))


def _create(ctx, physics_spec, values):
    physics_class = {TRIANGLE_MESH: FEMDriftDiffusionPhysics,
                     TETRAHEDRON_MESH: TetDriftDiffusionPhysics}.get(ctx.domain.grid_kind, DriftDiffusionPhysics)
    physics = physics_class(ctx.domain, temperature=values['temperature'],
                            linear_solver=ctx.solvers(physics_spec.name)['linear'],
                            tolerance=values['tolerance'], max_newton_iterations=values['max_iterations'],
                            max_bias_step=values['max_bias_step'], axisymmetric=is_axisymmetric(values),
                            carrier_models=_carrier_models(values), time_stepping=values['time_stepping'],
                            time_scheme=values['time_scheme'], time_step=values['time_step'],
                            time_tolerance=values['time_tolerance'], absolute_density=values['absolute_density'],
                            initial_time_step=values['initial_time_step'],
                            temperature_laws=bool(values['temperature_laws']), thickness=values['thickness'],
                            ac_generation_factor=values['ac_generation_factor'], quantum_model=quantum_model(values))
    physics.set_mirror_faces(mirror_faces(ctx.spec))   # contact currents / gate charges of the unfolded structure
    return physics


# Host bytes per window cell of one Newton step: ~47 COO entries (drift_diffusion._COUPLED_LAYOUT: 20 face blocks x 2
# faces per cell + 7 site blocks), three 8-byte arrays each: the kept CSR slot map (int64, its _PinnedPattern), the
# block values and their concatenation (float64); rows / cols are never formed (the pattern expands the scalar site
# graph). 3D (DriftDiffusionSystem3D): 3 faces per voxel, 67 COO entries. CSR entries once duplicates are summed (the
# cuDSS device copies): _base_csr_entries.
_COO_ENTRIES_PER_FACE, _COO_ENTRIES_PER_SITE = 20, 7
_COO_ARRAYS = 3
# field-driven generation features extend newton_layout: impact ionisation 24 face blocks (+48 COO per cell; the
# neighbour n / p columns of both continuity rows: +8 CSR entries), band-to-band tunnelling 16 face blocks (+32 COO, no
# new CSR entry), trap-assisted tunnelling 8 face blocks (+16 COO, no new CSR entry); the host LU keeps the
# counted fill of the blocks. Per face of a cell (x 3 in 3D):
_IMPACT_COO_PER_FACE, _IMPACT_CSR_PER_FACE = 24, 4
_TUNNELING_COO_PER_FACE = 16
_TRAP_TUNNELING_COO_PER_FACE = 8


def _coupled_entries(physics_spec, dimensions=2) -> tuple:
    """(COO, CSR) entries per window cell (3D: voxel; `dimensions` faces per cell) of the coupled Newton Jacobian with
    the enabled features' layout blocks."""
    types = {feature.type for feature in physics_spec.features if feature.enabled}
    impact, tunneling = 'impact_ionization' in types, 'band_to_band_tunneling' in types
    trap = TRAP_TUNNELING_FEATURE_TYPE in types
    coo = dimensions * (_COO_ENTRIES_PER_FACE + impact * _IMPACT_COO_PER_FACE + tunneling * _TUNNELING_COO_PER_FACE
                        + trap * _TRAP_TUNNELING_COO_PER_FACE
                        + releases_by_field(physics_spec) * FIELD_RELEASE_COO_PER_FACE)
    quantum = quantum_count(physics_spec)
    coo += quantum * (dimensions * QUANTUM_COO_PER_FACE + QUANTUM_COO_PER_SITE)
    return (coo + _COO_ENTRIES_PER_SITE, _base_csr_entries(dimensions) + impact * dimensions * _IMPACT_CSR_PER_FACE
            + quantum * quantum_csr_entries(dimensions))


def _base_csr_entries(dimensions) -> int:
    """CSR entries per cell without field-driven terms: Poisson row (2 d + 1) V + n + p, continuity rows (2 d + 1)
    carrier + (2 d + 1) V + the other carrier (29 in 2D, 39 in 3D)."""
    stencil = 2 * dimensions + 1
    return stencil + 2 + 2 * (2 * stencil + 1)


def _dimensions(context) -> int:
    """2, or 3 in a 3D model (tensor voxels, tetrahedra)."""
    return 3 if context.spec.is_3d else 2


class _NewtonSystem(NamedTuple):
    """Counts of the Newton systems on one mesh, read by the memory and the run-time estimate: potential sites (3
    unknowns each when coupled, + the quantum potentials), Jacobian entries, host bytes of the element-based generation
    terms per iteration."""
    sites: int
    coupled_coo: int
    coupled_csr: int
    poisson_coo: int
    poisson_csr: int
    fill_scale: float = 1.0          # factor work over the 5- / 7-point curves at equal unknowns (FEM node graph)
    element_field: bool = False
    element_field_bytes: float = 0.0


def _newton_system(mesh, context) -> _NewtonSystem:
    """_NewtonSystem of the window cells (tensor) or the mesh nodes (triangles, tetrahedra)."""
    if mesh.kind == TENSOR_MESH:
        dimensions, cells = _dimensions(context), math.prod(mesh.window_axis_cells)
        coo_per_cell, csr_per_cell = _coupled_entries(context.physics_spec, dimensions)
        return _NewtonSystem(cells, coo_per_cell * cells, csr_per_cell * cells,
                             (4 * dimensions + 1) * cells,   # 4 per face, d faces per cell, the cell charge term
                             (2 * dimensions + 1) * cells)
    nodes, edges = int(mesh.n_nodes), int(mesh.n_edges)
    types = {feature.type for feature in context.physics_spec.features if feature.enabled}
    element_field = bool(types & {'impact_ionization', 'band_to_band_tunneling'})   # _ELEMENT_FIELD_BLOCKS
    coo = ((_COO_ENTRIES_PER_EDGE + element_field * _ELEMENT_FIELD_COO_PER_EDGE
            + releases_by_field(context.physics_spec) * FIELD_RELEASE_COO_PER_FACE) * edges
           + (_COO_ENTRIES_PER_NODE + element_field * _ELEMENT_FIELD_COO_PER_NODE) * nodes)
    csr = ((_CSR_ENTRIES_PER_EDGE + element_field * _ELEMENT_FIELD_CSR_PER_EDGE) * edges
           + _CSR_ENTRIES_PER_NODE * nodes)
    tetrahedra = mesh.kind == TETRAHEDRON_MESH
    element_field_bytes = (element_field * (2 if tetrahedra else 1) * _ELEMENT_FIELD_ARRAYS_PER_ELEMENT * FLOAT64_BYTES
                           * float(mesh.n_elements))
    return _NewtonSystem(nodes, coo, csr, 4 * edges + nodes, 2 * edges + nodes,
                         FEM_FILL_FACTOR_3D[1] if tetrahedra else FEM_FILL_FACTOR, element_field, element_field_bytes)


# Triangle meshes (FEMDriftDiffusionSystem): COO entries of one Newton Jacobian per mesh edge (Poisson 4 + electron 8 +
# hole 8) and per node (charge 2 + recombination 4 + diagonal 1)
_COO_ENTRIES_PER_EDGE = 20
_COO_ENTRIES_PER_NODE = 7
# CSR entries (duplicates summed) with s = 2 edges + nodes stored entries of the node graph: Poisson row s V + n + p,
# continuity rows s carrier + s V + the other carrier: 5 s + 4 nodes (the tensor _base_csr_entries on any site graph)
_CSR_ENTRIES_PER_EDGE, _CSR_ENTRIES_PER_NODE = 10, 9
# element-based impact ionisation / band-to-band tunnelling: 12 face blocks + 2 site blocks (the neighbour n / p columns
# of both continuity rows: 4 new CSR entries per edge)
_ELEMENT_FIELD_COO_PER_EDGE, _ELEMENT_FIELD_COO_PER_NODE = 12, 2
_ELEMENT_FIELD_CSR_PER_EDGE = 4
_ELEMENT_FIELD_ARRAYS_PER_ELEMENT = 100   # float64 element data + the per-call 3 x 3 x 3 local derivatives (rough)
_TRIANGLE_HOST_ARRAYS_PER_NODE = 42      # float64 nodal state, inputs and outputs
_TRIANGLE_HOST_ARRAYS_PER_ELEMENT = 42   # float64 gradients, weights, least-squares map, element outputs


def _cudss_items(context, unknowns, csr_entries, poisson_unknowns, poisson_entries) -> dict:
    """from_items groups of the cuDSS 'linear' LUs of the Newton systems (made in the study: run items): the coupled one
    (unknowns, csr_entries) and the cold start's Poisson one (released after it); refresh peaks / solve vectors
    transient, factors external; the host CSR the physics'. Keys: _newton_estimate's."""
    mixed = resolved_back_end(context.solvers) == 'cudss_mixed'

    def held_bytes(rows, entries):
        """factorize_values plans from device values and keeps the full equilibrated E (+ the float32 copy when mixed),
        rhs buffer, row scale and the device route's index maps (no transpose map: an LU); later Newton steps refresh."""
        return (operator_copy_bytes(rows, entries, FLOAT64_BYTES, symmetric=False, mixed=mixed)
                + solve_buffer_bytes(rows, FLOAT64_BYTES, mixed)
                + index_map_bytes(rows, entries, symmetry_check=False, symmetric=False))

    def refactor_bytes(rows, entries):
        return refresh_peak_bytes(entries, FLOAT64_BYTES, symmetry_check=False, n_unknowns=rows, mixed=mixed)

    coupled = held_bytes(unknowns, csr_entries)
    # the cold start's Poisson LU is released before the coupled one is planned: its whole life is one phase before
    poisson = held_bytes(poisson_unknowns, poisson_entries) + refactor_bytes(poisson_unknowns, poisson_entries)
    permanent, extra = factor_device_bytes(unknowns, csr_entries, FLOAT64_BYTES, _dimensions(context), mixed,
                                           symmetric=False)
    poisson_item, refactor_item, solve_item = solver_items('linear', (
        ('Poisson cold start', 'cuDSS Poisson LU (copies, maps, refresh), before the coupled one',
         phase_before_items(poisson, coupled)),
        (CUDSS_REFACTOR_PHASE, 'cuDSS refactorisation per Newton step (refresh or probe peak)',
         refactor_bytes(unknowns, csr_entries)),
        (CUDSS_SOLVE_PHASE, 'cuDSS solve vectors (one solve or probe)',
         solve_peak_bytes(unknowns, FLOAT64_BYTES, mixed))))
    copies_item, = solver_items('linear', (('cuDSS coupled operator copies, rhs buffer, row scale and index maps',
                                            coupled),))
    factor_item, = solver_items('linear', (('cuDSS coupled LU factor (outside the cupy pool; the Poisson one is freed '
                                            'before it)', permanent),))
    # the 'linear' job's LUs of the Newton systems; the host Jacobian the physics'
    return {'run_items': [copies_item], 'transient_items': [poisson_item, refactor_item, solve_item],
            'host_items': [('host CSR and its equilibrated copy (float64)', 2 * (FLOAT64_BYTES + 4) * csr_entries)],
            'external_items': [factor_item], 'external_extra': extra,
            # solve-method steps (_newton_method): the Poisson LU lives through the cold start, the phases one step
            'poisson': [HeldObject(poisson_item[1], until='equilibrium')],
            'factor': [copies_item[0], HeldObject(refactor_item[1], until='factorise'), factor_item[0]],
            'solve': [HeldObject(solve_item[1], until='solve')]}


def _contact_count(physics_spec) -> int:
    return sum(feature.enabled and feature.type in _CONTACT_FEATURES for feature in physics_spec.features)


def _weight_items(context, back_end, sizes) -> dict:
    """{'host_items', 'transient_items', 'labels'} of the weight functions of the contact currents (terminal_currents): one
    value per contact and site, the pattern of their matrix and, where the back end keeps the Newton factor beside it
    (cuDSS, MUMPS, PARDISO), its own factor of one unknown per site. SuperLU: below the Newton factor, freed by then."""
    contacts, sites, entries = (_contact_count(context.physics_spec), sizes['poisson_unknowns'],
                                sizes['poisson_entries'])
    if not contacts:
        return {'host_items': [], 'transient_items': [], 'labels': []}
    # slot map and values per COO entry; column index, row and value per CSR entry; row pointer
    pattern = (2 * FLOAT64_BYTES * _newton_system(context.mesh, context).poisson_coo + (4 + 4 + FLOAT64_BYTES) * entries
               + 4 * sites)
    host = [('weight functions of the contact currents (float64) and their matrix',
             FLOAT64_BYTES * contacts * sites + pattern)]
    labels, transient = [host[0][0]], []
    if back_end in CUDSS_BACK_ENDS:
        mixed = back_end == 'cudss_mixed'
        permanent, extra = factor_device_bytes(sites, entries, FLOAT64_BYTES, _dimensions(context), mixed,
                                               symmetric=False)
        copies = (operator_copy_bytes(sites, entries, FLOAT64_BYTES, symmetric=False, mixed=mixed)
                  + solve_buffer_bytes(sites, FLOAT64_BYTES, mixed)
                  + index_map_bytes(sites, entries, symmetry_check=False, symmetric=False))
        transient = solver_items('linear', (('contact currents', 'cuDSS LU of the weight functions of the contact currents',
                                             permanent + extra + copies),))
        labels.append(HeldObject(transient[0][1], until='fields'))
    elif back_end in HOST_DIRECT_BACK_ENDS:
        components = sizes['unknowns'] // max(sites, 1)
        factor = _host_factor_items(context, sizes['fill'] / components ** 2, sites, entries, sizes['unknowns'])
        host.append(('host LU of the weight functions of the contact currents', sum(size for _, size in factor)))
        labels.append(host[1][0])
    return {'host_items': host, 'transient_items': transient, 'labels': labels}


def _newton_estimate(settings_values, context, items, coo_item, inputs_item, sites, priced, sizes) -> MemoryEstimate:
    """MemoryEstimate of a Newton solve over `items` (the device fields), the host COO arrays and per-site arrays
    (inputs_item) and the 'linear' job's factor, with its solve method (_newton_method; sites = (count, 'cells' / 'mesh
    nodes'), priced: _time_estimate prices it). sizes: unknowns, coo_entries, csr_entries (cuDSS / cusolver_qr),
    poisson_unknowns / _entries (cuDSS cold start), fill (counted entries of one factor triangle) and factor_entries
    (host LU)."""
    host_items = [coo_item, inputs_item] + transient_memory_items(settings_values, context.spec.study.type, sites[0])
    circuit_items = circuit_memory_items(context.physics_spec, context.spec.study.type, sizes['unknowns'])
    light_items = light_memory_items(context.physics_spec, sites[0], context.mesh)
    host_items += circuit_items + light_items
    groups = {'run_items': [], 'transient_items': [], 'external_items': [], 'external_extra': 0}
    labels = {'poisson': [], 'factor': [], 'solve': [], 'assembled': [coo_item[0]], 'inputs': [inputs_item[0]]}
    # as the runtime resolves 'auto' (the run backend, the size: PARDISO on the cpu from its size rule)
    linear = context.solvers.get('linear')
    back_end = ('scipy_splu' if linear is None else
                expected_back_end(linear.values, solver_backend(context.spec),
                                  n_unknowns=sizes['unknowns']))
    if linear_solver_cudss(context.solvers):
        cudss = _cudss_items(context, sizes['unknowns'], sizes['csr_entries'], sizes['poisson_unknowns'],
                             sizes['poisson_entries'])
        csr_items = cudss.pop('host_items')
        host_items += csr_items
        labels['assembled'] += [label for label, _ in csr_items]
        labels.update((key, cudss.pop(key)) for key in ('poisson', 'factor', 'solve'))
        groups.update(cudss)
        newton_factor_bytes = sum(size for _, size in groups['external_items'])
    elif back_end == 'cusolver_qr':   # QR on the device: its operator a device item, not estimated in run time
        items = list(items) + [('cusolver_qr operator (float64 CSR)',
                                2 * FLOAT64_CSR_ENTRY_BYTES * sizes['coo_entries'])]
        priced = False
        newton_factor_bytes = 0
    else:
        factor_items = _host_factor_items(context, sizes['fill'], sizes['unknowns'], sizes['factor_entries'])
        matrix_item = ('host sparse matrix (float64)', FLOAT64_CSR_ENTRY_BYTES * sizes['coo_entries'])
        host_items += factor_items + [matrix_item]
        labels['factor'] = [label for label, _ in factor_items]
        labels['assembled'].append(matrix_item[0])
        newton_factor_bytes = sum(size for _, size in factor_items)
    # geiger_mode: 2 unknowns per site on the graph of the coupled ones (factor entries by the block size squared)
    components = sizes['unknowns'] / max(sites[0], 1)
    geiger = geiger_memory(context, sites[0],
                           _newton_system(context.mesh, context).poisson_csr * _GEIGER_COMPONENTS ** 2,
                           linear_solver_cudss(context.solvers),
                           newton_factor_bytes * (_GEIGER_COMPONENTS / components) ** 2)
    host_items += geiger['host_items']
    groups['run_items'] = groups['run_items'] + geiger['run_items']
    groups['external_items'] = groups['external_items'] + geiger['external_items']
    groups['external_extra'] = max(groups['external_extra'], geiger['external_extra'])
    labels['geiger'] = geiger['labels']
    # frequency_response: the complex small-signal LU (host SuperLU: of the same fill) and its host arrays
    small_signal = small_signal_memory_items(context, sizes['unknowns'], sizes['csr_entries'],
                                             superlu_host_bytes(sizes['fill'], sizes['unknowns'], sizes['csr_entries']),
                                             newton_factor_bytes)
    host_items += small_signal['host_items']
    groups['external_items'] = groups['external_items'] + small_signal['external_items']
    weights = _weight_items(context, back_end, sizes)
    host_items += weights['host_items']
    groups['transient_items'] = groups['transient_items'] + weights['transient_items']
    labels['weights'] = weights['labels']
    labels['circuit'] = [label for label, _ in circuit_items]
    labels['photons'] = [label for label, _ in light_items]
    labels['small_signal'] = {key: small_signal[key] for key in ('linearise', 'assemble', 'factor', 'noise')}
    groups['external_extra'] = max(groups['external_extra'], small_signal['external_extra'])
    method = _newton_method(settings_values, context, sites, back_end, labels, priced)
    return MemoryEstimate.from_items(items, host_items=host_items, methods=(method,), **groups)


def _newton_method(settings_values, context, sites, back_end, labels, priced) -> SolveMethod:
    """SolveMethod of DriftDiffusionCore.solve in the model's study: the equilibrium Poisson Newton (cold start), the
    voltage ramp of coupled Newton steps (assembly, a factorisation unless a chord step, a solve) and the outputs, then in
    a frequency_response study the small-signal steps (definition_small_signal.small_signal_steps; the real Newton
    factors are freed before them); the run-time items of _time_estimate when priced (not for cusolver_qr). labels:
    memory item labels by step ('small_signal': small_signal_memory_items' step labels)."""
    count, where = sites
    quantum = quantum_count(context.physics_spec)
    per_site = COMPONENTS + quantum
    unknowns = per_site * int(count)
    ramp = _ramp_steps(settings_values, context) or 1
    time_dependent = context.spec.study.type == TIME_DEPENDENT_STUDY
    driven = (any(coupling.enabled and coupling.target == context.physics_spec.name
                  for coupling in context.spec.couplings)
              or material_follows_state(context, _MATERIAL_PROPERTY_NAMES))
    # _time_estimate's Newton parts (labelled TimeEstimates): per study step when driven in a time_dependent study or
    # transient (time_stepping 'transient': the time steps)
    transient = is_transient(settings_values, context.spec.study.type)
    newton_parts = ((_NEWTON_RAMP, NEWTON_TRANSIENT) if transient else
                    (_NEWTON_RAMP, _NEWTON_RE_SOLVE) if time_dependent and driven else (_NEWTON,))
    time_labels = time_item_labels(back_end)

    def work(key, parts=newton_parts):
        """Run-time labels of the Newton parts' item(s) `key` (_JACOBIAN_ASSEMBLY, time_item_labels entries)."""
        names = (key,) if isinstance(key, str) else tuple(key)
        return tuple(f'{part}: {name}' for part in parts for name in names) if priced else ()

    equilibrium_work = (work(_JACOBIAN_ASSEMBLY, (_EQUILIBRIUM_NEWTON,))
                        + work((time_labels['factorisations'], time_labels['solves']) + time_labels['factor_extras'],
                               (_EQUILIBRIUM_NEWTON,)))
    quantum_work = (work((_JACOBIAN_ASSEMBLY, time_labels['factorisations'], time_labels['solves'])
                         + time_labels['factor_extras'], (_QUANTUM_EQUILIBRIUM, _QUANTUM_PROFILES)) if quantum else ())
    geiger_work = work((_JACOBIAN_ASSEMBLY, time_labels['factorisations'], time_labels['solves'])
                       + time_labels['factor_extras'], (GEIGER_PART,))
    contact_work = (work((_JACOBIAN_ASSEMBLY, time_labels['factorisations'], time_labels['solves'])
                         + time_labels['factor_extras'], (_CONTACT_CURRENTS,)) if labels['weights'] else ())
    tolerance = float(settings_values['tolerance'])
    again = ''
    if driven:
        again = (' In a time-dependent study every time step whose generation or materials changed re-solves from the '
                 'last solution, usually in a few Newton steps.' if time_dependent else
                 ' Each round of the coupled solve re-solves from the last solution.')
    small_signal = small_signal_steps(context, unknowns, small_signal_back_end(context, unknowns, back_end),
                                      labels['small_signal'], priced)
    # frequency_response: reset_frequency_response frees the kept Newton factor before the complex one
    factor_labels = tuple(item if isinstance(item, HeldObject) or not small_signal else HeldObject(item, until='fields')
                          for item in labels['factor'])
    factorise, solved = direct_solve_steps(
        'linear', back_end, symmetric=False, factorised='at every Newton step',
        solution=('Each solve gives the Newton update of the potential and both carrier densities. Close to the '
                  'solution a few steps reuse the last factors instead of new ones (chord steps).'),
        factor=factor_labels, solve=labels['solve'],
        factor_work=work(time_labels['factorisations']), solve_work=work(time_labels['solves']))
    factorise = replace(factorise, terms=factorise.terms + ('chord_step',),
                        also_work=work(time_labels['factor_extras']))
    max_step = float(settings_values['max_bias_step'])
    steps = (
        # skipped by a sweep value continuing the previous value's state (_time_estimate: continued): also_work
        MethodStep('equilibrium', 'Find the potential at zero bias (Newton)',
                   f'With no voltage applied the carriers follow the potential, so only the potential of the '
                   f'{int(count):,} {where} is solved, starting from charge neutrality. Each Newton step factorises '
                   'its own, smaller matrix.',
                   role='linear', terms=('newton',),
                   creates=(tuple(labels['inputs']) + tuple(labels['poisson'])
                            + (() if photon_columns(context.physics_spec, context.mesh)
                               else tuple(labels['photons']))),
                   also_work=equilibrium_work,
                   equation=(r'-\nabla \cdot \left( \varepsilon \nabla \psi \right) = q \left( n_{i} '
                             r'\mathrm{e}^{-\psi / V_{T}} - n_{i} \mathrm{e}^{\psi / V_{T}} + N \right)'),
                   symbols=((r'n_{i} \mathrm{e}^{\psi / V_{T}}', 'electrons in equilibrium (Boltzmann statistics, '
                                                                 'Fermi level at 0 V)'),
                            (r'n_{i} \mathrm{e}^{-\psi / V_{T}}', 'holes in equilibrium'),
                            ('n_{i}', 'intrinsic carrier density of the material')),
                   diagram='drift_diffusion:bias=0'),
        *((quantum_method_step(quantum_work),) if quantum else ()),
        MethodStep('ramp', 'Raise the voltages in steps (continuation)',
                   f'The contact and gate voltages rise from 0 to their values in {ramp} step(s) of at most '
                   f"{max_step:g} V. Each step runs Newton from the last solution until "
                   f'the updates are below {tolerance:g}.' + again,
                   terms=('continuation', 'newton'),
                   equation=(r'V^{(k)} &= \frac{k}{K} V_{\text{set}}, \quad k = 1, \ldots, K \\ '
                             r'\psi_{m+1} &= \psi_{m} + V_{T} \, \mathrm{sign}\left( \delta \psi \right) '
                             r'\mathrm{ln}\left( 1 + \frac{\left| \delta \psi \right|}{V_{T}} \right) \\ '
                             r'n_{m+1} &= n_{m} \, \mathrm{e}^{\delta n / n_{m}} \quad \left( \delta n < 0 \right)'),
                   symbols=((r'V^{(k)}', 'contact and gate voltages of continuation step k'),
                            ('K', f'number of steps: {ramp}, each at most {max_step:g} V'),
                            (r'V_{\text{set}}', 'the voltages the model sets'),
                            (r'\delta \psi, \delta n', 'the Newton correction (next steps)'),
                            (r'\psi_{m+1}', 'a large potential correction is shortened to a logarithmic one, so a '
                                            'step never overshoots by many thermal voltages'),
                            (r'n_{m+1}', 'a falling carrier density shrinks by a factor and never turns negative '
                                         '(holes alike)')),
                   diagram=f'continuation:steps={ramp}'),
        *((transient_method_step(settings_values),) if transient else ()),
        *((circuit_method_step(driven_terminals(context.physics_spec), labels['circuit']),)
          if labels['circuit'] else ()),
        *((light_method_step(labels['photons'], context.physics_spec, context.mesh),)
          if photon_columns(context.physics_spec, context.mesh) else ()),
        MethodStep('assemble', 'Turn the equations into one matrix (Scharfetter-Gummel)',
                   f'Poisson\'s equation and the electron and hole currents link the {per_site} unknowns of each of '
                   f'the {int(count):,} {where} to their neighbours: one matrix of {unknowns:,} rows, rebuilt at every '
                   'Newton step from the latest solution.',
                   terms=('scharfetter_gummel',),
                   creates=tuple(HeldObject(label, since='equilibrium') for label in labels['assembled']),
                   work=work(_JACOBIAN_ASSEMBLY),
                   equation=(r'\mathcal{J}\left( \mathbf{x}_{m} \right) \delta \mathbf{x} &= -\mathbf{F}\left( '
                             r'\mathbf{x}_{m} \right) \\ F_{n,f} &= \frac{\mu_{n} V_{T} S_{f}}{d_{f}} \left[ n_{L} '
                             r'B\left( -\Delta_{f} \right) - n_{R} B\left( \Delta_{f} \right) \right] \\ B(x) &= '
                             r'\frac{x}{\mathrm{e}^{x} - 1}, \quad \Delta_{f} = \frac{\psi_{R} - \psi_{L}}{V_{T}}'),
                   symbols=((r'\mathbf{x}_{m}', f'potential, electron and hole density of every one of the '
                                                f'{int(count):,} {where} after Newton step m'),
                            (r'\mathbf{F}', 'the residual: per cell the charge balance of Poisson and the electron '
                                            'and hole balance (flux out plus recombination minus generation); zero at '
                                            'the solution'),
                            (r'\mathcal{J}', 'the Jacobian: how every residual changes with every unknown'),
                            ('F_{n,f}', 'electrons crossing face f from cell L to cell R per second (holes alike '
                                        'with the sign of the drift reversed)'),
                            ('S_{f} / d_{f}', 'face area over the distance of the two centres (on triangles: the '
                                              'edge weight of the linear elements)'),
                            ('B', 'the Bernoulli function: it blends diffusion and drift exactly for a constant '
                                  'field along the face, so steep junctions stay stable'),
                            (r'\Delta_{f}', 'potential step across the face in thermal voltages (plus the jump of '
                                            'the intrinsic density at a material interface)')),
                   diagram='drift_diffusion:flux=1'),
        factorise, solved,
        MethodStep('fields', 'Write the fields back to the mesh',
                   'The potential, the carrier densities and the currents become the fields on the mesh. The current of '
                   'a contact is summed over the whole device with a weight that is 1 at the contact, 0 at the others '
                   'and falls where few carriers are (one more small linear system): next to the contact the current '
                   'would be lost between huge drift and diffusion parts.',
                   role='linear' if labels['weights'] else '', creates=tuple(labels['weights']),
                   work=(_INPUTS_OUTPUTS,) if priced else (), also_work=contact_work,
                   equation=(r'\mathbf{J} = \mathbf{J}_{n} + \mathbf{J}_{p}, \quad I_{c} = -\int \mathbf{J} \cdot '
                             r'\nabla g_{c} \, \mathrm{d}V, \quad \nabla \cdot \left( \left| \mathbf{J} '
                             r'\right|_{\text{gross}} \nabla g_{c} \right) = 0'),
                   symbols=((r'\mathbf{J}', 'total current density'),
                            (r'I_{c}', 'current of contact c, positive when it flows out of the contact into the '
                                       'device (per metre of depth in 2D)'),
                            ('g_{c}', 'weight of contact c: 1 at the contact, 0 at every other one'),
                            (r'\left| \mathbf{J} \right|_{\text{gross}}', 'drift and diffusion parts of both '
                                                                          'carriers, added without their signs'))),
        *((geiger_method_step(context.physics_spec, labels['geiger'], geiger_work),) if labels['geiger'] else ()),
        *small_signal)
    set_up = (f'The potential{"," if quantum else " and"} the electron and hole densities'
              f'{" and the quantum potentials" if quantum else ""} are {per_site} unknowns on each of the '
              f'{int(count):,} {where}: {unknowns:,} unknowns. The build places doping, contacts and gates; no matrix '
              'is built yet.')
    return SolveMethod(steps, set_up=set_up, diagram=f'drift_diffusion:unknowns={int(unknowns)}',
                       **_DRIFT_DIFFUSION_EQUATIONS)


# the governing equations of the drift-diffusion solve (SolveMethod.equation, drift_diffusion.py header): steady
# Poisson and carrier continuity, Einstein relation D = mu V_T, SRH + radiative + Auger recombination
_DRIFT_DIFFUSION_EQUATIONS = dict(
    equation=(r'-\nabla \cdot \left( \varepsilon \nabla \psi \right) &= q \left( p - n + N \right) \\ '
              r'\nabla \cdot \mathbf{J}_{n} &= q \left( R - G \right), \quad \nabla \cdot \mathbf{J}_{p} = '
              r'-q \left( R - G \right) \\ \mathbf{J}_{n} &= q \mu_{n} \left( V_{T} \nabla n - n \nabla \psi \right), '
              r'\quad \mathbf{J}_{p} = -q \mu_{p} \left( V_{T} \nabla p + p \nabla \psi \right) \\ R &= \left( n p - '
              r'n_{i}^{2} \right) \left[ \frac{1}{\tau_{p} \left( n + n_{i} \right) + \tau_{n} \left( p + n_{i} '
              r'\right)} + B_{\text{rad}} + C_{n} n + C_{p} p \right]'),
    symbols=((r'\psi', 'electrostatic potential'), ('n, p', 'electron and hole densities'),
             (r'\varepsilon', 'permittivity'), ('q', 'elementary charge'),
             ('N', 'net doping: donors minus acceptors'),
             (r'\mathbf{J}_{n}, \mathbf{J}_{p}', 'electron and hole current densities: drift in the field plus '
                                                 'diffusion down the density slope'),
             (r'\mu_{n}, \mu_{p}', 'electron and hole mobilities'),
             ('V_{T}', 'thermal voltage, Boltzmann constant times temperature over q (diffusion constant = mobility '
                       'times V_T)'),
             ('R', 'recombination per volume: through traps (Shockley-Read-Hall), radiative and Auger'),
             ('G', 'generation per volume (light absorbed, coupled from an optical physics)'),
             ('n_{i}', 'intrinsic carrier density'), (r'\tau_{n}, \tau_{p}', 'carrier lifetimes'),
             (r'B_{\text{rad}}, C_{n}, C_{p}', 'radiative and Auger coefficients')))


_GEIGER_COMPONENTS = 2   # unknowns per site of geiger_mode


def _feature_field_items(context, cells) -> list:
    """The output fields that features add: bulk_traps, geiger_mode."""
    items = trap_field_items(context.physics_spec, cells)
    if not has_geiger_mode(context.physics_spec):
        return items
    return items + [(f'avalanche probability fields ({len(TRIGGER_FIELD_INFOS)} x float32)',
                     len(TRIGGER_FIELD_INFOS) * FLOAT32_BYTES * int(cells))]


def _triangle_memory_estimate(settings_values, mesh, context):
    """FEMDriftDiffusionPhysics: float32 per-element fields on the run backend; host Newton COO arrays, float64
    matrix and SuperLU factor of 3 unknowns per P1 node (cuDSS: _cudss_items), nodal and element float64 arrays
    (uncalibrated)."""
    system, elements = _newton_system(mesh, context), int(mesh.n_elements)
    nodes = system.sites
    items = [(f'element fields ({len(SEMICONDUCTOR_FIELD_INFOS)} x float32)',
              len(SEMICONDUCTOR_FIELD_INFOS) * FLOAT32_BYTES * elements)] + _feature_field_items(context, elements)
    coo_item = ('Newton COO arrays', _COO_ARRAYS * FLOAT64_BYTES * system.coupled_coo)
    per_element = (_TRIANGLE_HOST_ARRAYS_PER_ELEMENT + system.element_field * _ELEMENT_FIELD_ARRAYS_PER_ELEMENT
                   + _MOVING_TEMPERATURE_HOST_ARRAYS * _temperature_moves(settings_values, context))
    inputs_item = ('nodal and element arrays (float64)',
                   FLOAT64_BYTES * (_TRIANGLE_HOST_ARRAYS_PER_NODE * nodes + per_element * elements))
    return _newton_estimate(settings_values, context, items, coo_item, inputs_item, (nodes, 'mesh nodes'), True,
                            {'unknowns': COMPONENTS * nodes, 'coo_entries': system.coupled_coo,
                             'csr_entries': system.coupled_csr,
                             'poisson_unknowns': nodes, 'poisson_entries': system.poisson_csr,
                             'fill': mesh_factor_entries(mesh, 1, COMPONENTS * nodes, COMPONENTS),
                             'factor_entries': system.coupled_csr})


# Tetrahedron meshes (TetDriftDiffusionSystem): the triangle entry counts per mesh edge and node (~7 edges per node, the
# 3D Kuhn split: 7 exactly); host LU: the counted fill x the block size squared; element arrays ~2x the triangle ones
# (6 edges, 4 corners): uncalibrated
_TETRAHEDRON_HOST_ARRAYS_PER_ELEMENT = 84


def _tetrahedron_memory_estimate(settings_values, mesh, context):
    """TetDriftDiffusionPhysics: float32 per-element fields (with the z components) on the run backend; host Newton COO
    arrays, float64 matrix and the SuperLU factor (counted fill) of 3 unknowns per P1 node (cuDSS: _cudss_items, 3D),
    nodal and
    element float64 arrays (uncalibrated)."""
    system, elements = _newton_system(mesh, context), int(mesh.n_elements)
    nodes = system.sites
    field_count = len(SEMICONDUCTOR_FIELD_INFOS) + len(SEMICONDUCTOR_3D_FIELD_INFOS)
    items = [(f'element fields ({field_count} x float32)', field_count * FLOAT32_BYTES * elements)]
    items += _feature_field_items(context, elements)
    coo_item = ('Newton COO arrays', _COO_ARRAYS * FLOAT64_BYTES * system.coupled_coo)
    per_element = (_TETRAHEDRON_HOST_ARRAYS_PER_ELEMENT
                   + system.element_field * 2 * _ELEMENT_FIELD_ARRAYS_PER_ELEMENT)   # 4 x 4 x 3 local derivatives
    inputs_item = ('nodal and element arrays (float64)',
                   FLOAT64_BYTES * (_TRIANGLE_HOST_ARRAYS_PER_NODE * nodes + per_element * elements))
    unknowns = COMPONENTS * nodes
    return _newton_estimate(settings_values, context, items, coo_item, inputs_item, (nodes, 'mesh nodes'), True,
                            {'unknowns': unknowns, 'coo_entries': system.coupled_coo,
                             'csr_entries': system.coupled_csr,
                             'poisson_unknowns': nodes, 'poisson_entries': system.poisson_csr,
                             'fill': mesh_factor_entries(mesh, 1, unknowns, COMPONENTS),
                             'factor_entries': system.coupled_csr})


def _host_factor_items(context, fill, unknowns, entries, chosen_at=None) -> list:
    """Host items of the coupled Newton LU of `fill` counted entries in one triangle: SuperLU's
    (core.memory_estimate.superlu_host_bytes) or that of a MUMPS / PARDISO back end (the kept factor per unknown
    count) x host_direct.superlu_bytes_scale (real LU; float32 values when mixed) + its own
    copies (host_direct.solver_host_bytes); the cold start's Poisson factor is released before the coupled
    one is factored and stays below it. chosen_at: the unknowns 'auto' picks the back end by (None: these)."""
    back_end = linear_host_direct_at(context, chosen_at or unknowns)
    if back_end is None:
        return [('SuperLU L + U factors (counted fill)',
                 superlu_host_bytes(fill, unknowns, entries, complex_values=False))]
    label, mixed = factor_label(back_end), host_direct_precision(back_end) == 'mixed'
    superlu_bytes = host_counted_lu_bytes(fill, unknowns) * FLOAT64_CSR_ENTRY_BYTES / COMPLEX128_CSR_ENTRY_BYTES
    return [(f"{label} LU factor ({'float32' if mixed else 'float64'}, counted fill)",
             int(superlu_bytes * superlu_bytes_scale(back_end, symmetric=False, complex_values=False))),
            (f'{label} solver copies (equilibrated operator, row scale; mixed: GMRES vectors)',
             solver_host_bytes(unknowns, entries, complex_values=False, mixed=mixed, symmetric=False,
                               library=back_end))]


def _memory_estimate(settings_values, mesh, context):
    """Device: the float32 full-grid fields (+ the cusolver_qr operator); host: the Newton COO arrays, the float64
    sparse matrix, the SuperLU factor of 3 unknowns per window cell (scipy_splu) and the float64 state arrays; cuDSS:
    _cudss_items instead of the SuperLU ones; triangle meshes: _triangle_memory_estimate, tetrahedra:
    _tetrahedron_memory_estimate. With the solve method."""
    if mesh.kind == TRIANGLE_MESH:
        return _triangle_memory_estimate(settings_values, mesh, context)
    if mesh.kind == TETRAHEDRON_MESH:
        return _tetrahedron_memory_estimate(settings_values, mesh, context)
    dimensions = _dimensions(context)
    window_cells = math.prod(mesh.window_axis_cells)   # 3D: voxels
    quantum = quantum_count(context.physics_spec)
    unknowns = (COMPONENTS + quantum) * window_cells
    coo_per_cell, csr_per_cell = _coupled_entries(context.physics_spec, dimensions)
    entries = coo_per_cell * window_cells
    field_count = (len(SEMICONDUCTOR_FIELD_INFOS) + (len(SEMICONDUCTOR_3D_FIELD_INFOS) if dimensions == 3 else 0)
                   + (len(QUANTUM_FIELD_INFOS) if quantum else 0))
    items = [(f'fields ({field_count} x float32)', field_count * FLOAT32_BYTES * int(mesh.n_cells))]
    items += _feature_field_items(context, mesh.n_cells)
    coo_item = ('Newton COO arrays', _COO_ARRAYS * FLOAT64_BYTES * entries)
    inputs_item = ('state, inputs and face arrays (float64)',
                   (_SOLVE_HOST_ARRAYS + 8 * (dimensions - 2)
                    + _THERMAL_HOST_ARRAYS * bool(settings_values['temperature_laws'])
                    + _MOVING_TEMPERATURE_HOST_ARRAYS * _temperature_moves(settings_values, context)
                    + QUANTUM_HOST_ARRAYS * quantum) * FLOAT64_BYTES * window_cells)
    # cuDSS Poisson: the 5-point (3D: 7-point) window system; host LU: dense 3 x 3 cell blocks in the factor of the
    # window grid
    fill = (COMPONENTS + quantum) ** 2 * box_dissection_entries(
        mesh.window_axis_cells, ordered_leaves=linear_host_direct_at(context, unknowns) is None)
    return _newton_estimate(settings_values, context, items, coo_item, inputs_item,
                            (window_cells, 'cells' if dimensions == 2 else 'voxels'), True,
                            {'unknowns': unknowns, 'coo_entries': entries,
                             'csr_entries': csr_per_cell * window_cells,
                             'poisson_unknowns': window_cells, 'poisson_entries': (2 * dimensions + 1) * window_cells,
                             'fill': fill,
                             'factor_entries': csr_per_cell * window_cells})


# run-time estimate guesses (calibrate from the summary physics counters newton_iterations / continuation_steps /
# cold_starts): Newton iterations per continuation step (quadratic from the converged neighbour; a warm re-solve after
# a generation change is one step) and of the equilibrium start (nonlinear Poisson from charge neutrality)
NEWTON_ITERATIONS_PER_STEP_GUESS = 6
EQUILIBRIUM_NEWTON_ITERATIONS_GUESS = 10
# of those, chord steps on the last factor (drift_diffusion _CHORD_START: once a quadratic Newton's update is below 1e-2,
# ~2 more solves reach the 1e-8 tolerance), per continuation step and per equilibrium start: no Jacobian values, no
# factorisation (their residual assembly, ~1/3 of an iteration's host work, is left out)
CHORD_STEPS_PER_STEP_GUESS = 2
EQUILIBRIUM_CHORD_STEPS_GUESS = 2
# host bytes moved per Jacobian COO entry by one Newton iteration (value concatenation, the slot bincount of
# drift_diffusion._PinnedPattern (pinned rows into a dummy slot: no kept-entry take, 24 B less), L1 equilibration, the
# CSC conversion of SuperLU; calibrate against solve_seconds minus the factor_seconds)
NEWTON_ASSEMBLY_BYTES_PER_ENTRY = 126
# numpy calls (definition_helpers.numpy_calls: host_stream latency each) of one Newton iteration, counted from
# drift_diffusion: coupled = _coupled_system ~212 (B(delta), B(-delta) + 2 derivatives ~47, recombination ~27, 27
# block broadcasts + 1 concatenation; one n_i: varying n_i adds two more B) + the _newton update ~58 + _linear_solve ~15
# (pinned-set compare, slot bincount, L1 equilibration, canonical CSR wrap); Poisson = _poisson_system ~35 + the
# equilibrium update ~25 + _linear_solve ~15
_COUPLED_NEWTON_NUMPY_CALLS = 285
# extra numpy calls per coupled iteration of the carrier models (carrier_models.CarrierStatistics.terms): Fermi-Dirac
# ~4 inverse-F_1/2 Newton steps of ~30 calls + the degeneracy terms ~40; incomplete ionisation ~30 (guesses)
_FERMI_DIRAC_NUMPY_CALLS = 160
_IONIZATION_NUMPY_CALLS = 30
_LOCAL_TEMPERATURE_NUMPY_CALLS = 16   # with a coupled lattice temperature (tau factors, 1 / tau_f; a uniform one: 0)
# transient with a coupled lattice temperature, per Newton iteration: the inputs of each stage time (set_inputs ~200
# calls) and the heat of each accepted step (~100) over NEWTON_ITERATIONS_PER_STAGE_GUESS (counted roughly: a guess)
_MOVING_TEMPERATURE_NUMPY_CALLS = 100
_FLOAT32_SMALLEST = 1.1754944e-38   # smallest normal float32: a smaller n_intrinsic underflows the MaterialGrid
_POISSON_NEWTON_NUMPY_CALLS = 75
_SOLVE_HOST_ARRAYS = 44             # float64 window arrays of set_inputs / outputs per solve (the memory estimate's)
_THERMAL_HOST_ARRAYS = 16           # more with temperature_laws: coefficients, scaled values, tau and its face means
# more in a transient with a coupled lattice temperature: the kept material inputs (9 + up to 17 optional arrays), the
# generation, the ramp's temperatures and the heat summed per step
_MOVING_TEMPERATURE_HOST_ARRAYS = 32
# run-time item labels (_time_estimate's Newton parts prefix theirs '<part>: '; the solve method names them)
_EQUILIBRIUM_NEWTON, _NEWTON, _NEWTON_RAMP, _NEWTON_RE_SOLVE = ('equilibrium Newton', 'Newton', 'Newton ramp',
                                                                'Newton re-solve')
_CONTACT_CURRENTS = 'contact currents'   # their weight functions: one factorisation, a solve per contact
# cold start with the density-gradient correction: Poisson + the density profiles, and the profiles at one potential
_QUANTUM_EQUILIBRIUM, _QUANTUM_PROFILES = 'quantum equilibrium', 'quantum profiles'
_JACOBIAN_ASSEMBLY = 'Jacobian assembly'
_INPUTS_OUTPUTS = 'inputs and outputs'
_MATERIAL_PROPERTY_NAMES = tuple(param.name for param in _MATERIAL_PROPERTIES)


def _ramp_steps(settings_values, context):
    """Continuation steps of a cold solve: the largest |voltage| of the enabled contacts / gates over max_bias_step
    (generation alone ramps in one step); None when a voltage does not resolve to a number. With an external circuit
    its largest DC source voltage stands for the driven ones (a guess)."""
    largest = (largest_source_voltage(context.physics_spec, context.parameters)
               if driven_terminals(context.physics_spec) else 0.0)
    for feature in context.physics_spec.features:
        if not (feature.enabled and feature.type in _HELD_FEATURES):
            continue
        try:
            values = resolve_values(DRIFT_DIFFUSION.feature_type(feature.type).params, feature.params,
                                    context.parameters)
            if values['drive'] != 'circuit':
                largest = max(largest, abs(float(values['voltage'])))
        except (ValueError, TypeError):   # reported by validate
            return None
    return max(math.ceil(largest / settings_values['max_bias_step'] - 1e-9), 1)


# Newton systems that plan a cuDSS factor per cold solve (equilibrium Poisson n, coupled 3 n: the role's cudss_plans
# counts both; re-solves refactorise the kept coupled plan); a frequency_response study adds the small-signal ones
def _planned_systems(context) -> int:
    """Systems that plan a cuDSS factor in one cold run: what the role's cudss_plans counter adds up."""
    return (2 + (context.study.type == FREQUENCY_RESPONSE_STUDY) * small_signal_factors(context)
            + 2 * bool(quantum_count(context.physics_spec))   # its equilibrium systems
            + bool(_contact_count(context.physics_spec))      # the weights of the contact currents
            + has_geiger_mode(context.physics_spec))


def _counted(estimate, counter, plan_share, factorized_share=1.0):
    """Copy with every item's counter set to `counter` (() = not measured on its own), a factorisation item's x
    factorized_share (the iterations that factorise); a cuDSS plan item keeps the role's cudss_plans counter x
    plan_share (the plans of every Newton part), dropped at plan_share 0 (kept plan)."""
    items = []
    for item in estimate.items:
        if item.unit == 'factorisation':
            items.append(replace(item, counter=counter, counter_scale=factorized_share))
        elif item.unit != 'plan':
            items.append(replace(item, counter=counter))
        elif plan_share > 0.0:
            items.append(replace(item, counter_scale=plan_share))
    return replace(estimate, items=tuple(items))


def _temperature_moves(settings_values, context) -> bool:
    """Whether the lattice temperature changes inside the carrier time steps: time_stepping 'transient' in a
    time_dependent study with temperature_laws and a coupling into the physics (heat or another one: an upper bound)."""
    return (bool(settings_values['temperature_laws']) and is_transient(settings_values, context.spec.study.type)
            and any(coupling.enabled and coupling.target == context.physics_spec.name
                    for coupling in context.spec.couplings))


def _model_numpy_calls(settings_values) -> int:
    """Extra numpy calls per coupled Newton iteration of the carrier-model settings."""
    calls = _FERMI_DIRAC_NUMPY_CALLS if settings_values['statistics'] == FERMI_DIRAC else 0
    calls += _LOCAL_TEMPERATURE_NUMPY_CALLS if settings_values['temperature_laws'] else 0
    return calls + (_IONIZATION_NUMPY_CALLS if settings_values['incomplete_ionization'] else 0)


def _newton_part(context, label, system, components, iterations, chord_steps, limit, per_step, counter, plans=True,
                 extra_calls=0):
    """Newton iterations (items labelled '<label>: ...') on the _NewtonSystem with `components` unknowns per site: one
    solve of the 'linear' role each, the host Jacobian assembly and one factorisation for all but the chord steps (a
    real LU: sparse_direct SuperLU or cuDSS, one plan per part unless plans=False: a re-solve on the kept plan);
    extra_calls: numpy calls of the carrier models per coupled iteration (_model_numpy_calls)."""
    coupled = components > 1
    dimensions = _dimensions(context)
    coo_entries = float(system.coupled_coo if coupled else system.poisson_coo)
    factorizations = max(iterations - chord_steps, min(iterations, 1.0))
    factorized_share = factorizations / iterations if iterations > 0.0 else 1.0
    assembly = te.TimeItem(_JACOBIAN_ASSEMBLY, 'iteration', factorizations, 'guess',
                           (te.HostStream(NEWTON_ASSEMBLY_BYTES_PER_ENTRY * coo_entries
                                          + coupled * system.element_field_bytes),
                            numpy_calls(_COUPLED_NEWTON_NUMPY_CALLS + extra_calls if coupled
                                        else _POISSON_NEWTON_NUMPY_CALLS)),
                           limit=limit, per_step=per_step, counter=counter, counter_scale=factorized_share)
    # priced on the scalar 5-point host LU curve at 3 n unknowns: the 3 x 3 cell blocks fill ~b^1.5 = 5x more (no
    # block size in te.HostLU yet); cuDSS likewise on its 5-point curves
    value_bytes = FLOAT64_BYTES   # real LU on every back end (cuDSS and SuperLU)
    solver = context.solver_work('linear', unknowns=float(components * system.sites),
                                 nnz=float(system.coupled_csr if coupled else system.poisson_csr),
                                 value_bytes=value_bytes, dimensions=dimensions,
                                 factor_scale=system.fill_scale, solve_scale=system.fill_scale,
                                 solves=iterations, solves_kind='guess', factorizations=factorizations,
                                 factorizations_kind='guess', per_step=per_step,
                                 # cuDSS: factorize_values refreshes device values (the device curve) and defers each
                                 # refreshed factor's check to its Newton solve (R3 check items, no probe solve)
                                 device_values=True,
                                 auto_unknowns=float((COMPONENTS + quantum_count(context.physics_spec)) * system.sites),
                                 backend='cpu')   # factorize_host on either backend
    plan_share = 1.0 / _planned_systems(context) if plans else 0.0
    return te.combine((te.TimeEstimate((assembly,)),
                       _counted(solver, counter, plan_share, factorized_share))).labelled(label)


def _doping_follows_live(context) -> bool:
    """Whether an enabled doping or doping_profile feature reads a live parameter of a reused build
    (TimeContext.live_parameters): its set_doping / set_doping_profile cold-starts the kept state."""
    live = context.live_parameters
    if not live:
        return False
    for feature in context.physics_spec.features:
        followed = {'doping': ('donors', 'acceptors'), DOPING_PROFILE: FOLLOWED_PROFILE_PARAMS}.get(feature.type, ())
        if not (feature.enabled and followed and isinstance(feature.params, dict)):
            continue
        for name in followed:
            value = feature.params.get(name)
            try:
                if isinstance(value, str) and not referenced_names(value).isdisjoint(live):
                    return True
            except ExpressionError:   # reported by validate
                continue
    return False


def _time_estimate(settings_values, mesh, context):
    """Host Newton: per iteration the Jacobian assembly and one factorisation + solve of the 'linear' role. Cold solve =
    the equilibrium Poisson Newton + the voltage ramp (continuation steps of max_bias_step); a re-solve (coupled
    generation, state-dependent material) = one warm continuation step, per step of a time_dependent study. One recipe
    on every mesh kind (_newton_system)."""
    system = _newton_system(mesh, context)
    cells = float(context.window_cells())   # device field entries (triangles, tetrahedra: elements)
    newton_limit = int(settings_values['max_iterations'])
    # a later sweep value continuing the previous value's converged state (TimeContext.continues_previous: a warm_start
    # study on the same mesh, seed_warm_start, or a reuse_build sweep's kept session, whose reset_records keeps it): no
    # equilibrium start, one continuation step (its voltage change is not known per value); a live doping value of a
    # reused build cold-starts instead (set_doping)
    continued = (not context.time_dependent and context.continues_previous
                 and not _doping_follows_live(context))
    ramp = 1 if continued else (_ramp_steps(settings_values, context) or 1)
    driven = coupling_target(context) or material_follows_state(context, _MATERIAL_PROPERTY_NAMES)
    transient = context.time_dependent and steps_in_time(settings_values)
    per_step = context.time_dependent and (driven or transient)
    re_solves = 1.0 if per_step else (context.static_solves()[0] - 1.0 if driven else 0.0)
    newton_counter = ('solvers', context.name, 'counters', 'newton_iterations')
    # lagged tunnelling terms (definition_tunneling): each solve adds LAGGED_RESOLVES_GUESS one-step re-solves
    lagged = LAGGED_RESOLVES_GUESS if lagged_tunneling(context.physics_spec) else 0
    cold = (ramp + lagged) * NEWTON_ITERATIONS_PER_STEP_GUESS
    cold_chord = (ramp + lagged) * CHORD_STEPS_PER_STEP_GUESS
    ramp_limit = ramp + lagged
    ports = driven_terminals(context.physics_spec)
    if ports:   # external circuit: more rounds, each with the terminal responses (definition_circuit)
        rounds = ramp_limit + CIRCUIT_ROUNDS_GUESS
        cold, cold_chord = circuit_iterations(ports, rounds, rounds * NEWTON_ITERATIONS_PER_STEP_GUESS,
                                              rounds * CHORD_STEPS_PER_STEP_GUESS)
        newton_counter = ()   # it does not count the response solves
        ramp_limit = max(rounds, 2 * ramp_limit)
    re_solve_counts = (NEWTON_ITERATIONS_PER_STEP_GUESS, CHORD_STEPS_PER_STEP_GUESS)
    photons = photon_columns(context.physics_spec, mesh)
    if photons:   # as many more solves on every factor (the photon rows)
        cold, cold_chord = photon_solves(cold, cold_chord, photons)
        re_solve_counts = photon_solves(*re_solve_counts, photons)
        newton_counter = ()
    host_values = _SOLVE_HOST_ARRAYS * cells
    if mesh.kind != TENSOR_MESH:   # nodal + element arrays (the memory estimate's)
        per_element = (_TETRAHEDRON_HOST_ARRAYS_PER_ELEMENT if mesh.kind == TETRAHEDRON_MESH
                       else _TRIANGLE_HOST_ARRAYS_PER_ELEMENT)
        host_values = _TRIANGLE_HOST_ARRAYS_PER_NODE * system.sites + per_element * cells
    io_ops = (te.HostStream(2 * FLOAT64_BYTES * host_values),
              te.Transfer((len(SEMICONDUCTOR_FIELD_INFOS) + len(SEMICONDUCTOR_SCHEMA)) * FLOAT32_BYTES * cells),
              te.PythonCalls(150))
    parts = [] if continued else [
        _newton_part(context, _EQUILIBRIUM_NEWTON, system, 1, float(EQUILIBRIUM_NEWTON_ITERATIONS_GUESS),
                     float(EQUILIBRIUM_CHORD_STEPS_GUESS), newton_limit, False, ())]
    extra_calls = (_model_numpy_calls(settings_values) + light_numpy_calls(context.physics_spec)
                   + quantum_numpy_calls(context.physics_spec)
                   + TRAP_NUMPY_CALLS * bool(bulk_trap_features(context.physics_spec)))
    quantum = quantum_count(context.physics_spec)
    components = COMPONENTS + quantum
    if quantum and not continued:   # the quantum-confined equilibrium of a cold start (iteration counts: guesses)
        coo, csr = equilibrium_entries(quantum, _dimensions(context))
        profiles = float(profile_iterations(quantum))
        parts += [_newton_part(context, _QUANTUM_EQUILIBRIUM,
                               system._replace(coupled_coo=coo * system.sites, coupled_csr=csr * system.sites),
                               1 + quantum, float(EQUILIBRIUM_ITERATIONS_GUESS), 0.0, newton_limit, False, ()),
                  _newton_part(context, _QUANTUM_PROFILES, system, 1, profiles, 0.0, 10 * profiles, False, ())]
    if transient:   # time steps: definition_transient.transient_iterations per runner step (time_step)
        iterations, chord_steps, stage_steps = transient_iterations(settings_values)
        if ports:
            iterations, chord_steps = circuit_iterations(ports - 1, stage_steps, iterations, chord_steps,
                                                         STAGE_ROUNDS_GUESS)
            stage_steps *= STAGE_ROUNDS_GUESS + 1
        parts += [_newton_part(context, _NEWTON_RAMP, system, components, float(cold), float(cold_chord),
                               ramp_limit * newton_limit, False, (), extra_calls=extra_calls),
                  _newton_part(context, NEWTON_TRANSIENT, system, components, iterations, chord_steps,
                               stage_steps * newton_limit, True, (), plans=False,
                               extra_calls=extra_calls + (_MOVING_TEMPERATURE_NUMPY_CALLS
                                                          * _temperature_moves(settings_values, context))),
                  te.TimeEstimate((te.TimeItem(_INPUTS_OUTPUTS, 'solve', 1.0, 'bounded', io_ops, per_step=True),)),
                  transient_dt_limit(settings_values)]
    elif per_step:   # newton_iterations then counts the cold and the per-step iterations together: no counter
        parts += [_newton_part(context, _NEWTON_RAMP, system, components, float(cold), float(cold_chord),
                               ramp_limit * newton_limit, False, (), extra_calls=extra_calls),
                  _newton_part(context, _NEWTON_RE_SOLVE, system, components,
                               float((1 + lagged) * re_solve_counts[0]),
                               float((1 + lagged) * re_solve_counts[1]), (1 + lagged) * newton_limit, True,
                               (), plans=False, extra_calls=extra_calls),
                  te.TimeEstimate((te.TimeItem(_INPUTS_OUTPUTS, 'solve', 1.0, 'bounded', io_ops, per_step=True),))]
    else:
        iterations = cold + re_solves * (1 + lagged) * re_solve_counts[0]
        chord_steps = cold_chord + re_solves * (1 + lagged) * re_solve_counts[1]
        parts += [_newton_part(context, _NEWTON, system, components, float(iterations), float(chord_steps),
                               (ramp_limit + re_solves * (1 + lagged)) * newton_limit, False, newton_counter,
                               extra_calls=extra_calls),
                  te.TimeEstimate((te.TimeItem(_INPUTS_OUTPUTS, 'solve', 1.0 + re_solves,
                                               'exact' if re_solves == 0 else 'guess', io_ops),))]
    contacts = float(_contact_count(context.physics_spec))
    if contacts:   # once after the last solve; time steps mostly keep the weights of an earlier one (one per runner step)
        parts.append(_newton_part(context, _CONTACT_CURRENTS, system, 1, contacts, contacts - 1.0, contacts, per_step,
                                  ()))
    if has_geiger_mode(context.physics_spec):
        iterations, kept = geiger_iterations(context.physics_spec, ramp)
        if per_step:
            re_solves = 0.0
        parts.append(_newton_part(context, GEIGER_PART,
                                  system._replace(coupled_coo=_GEIGER_COMPONENTS * system.poisson_coo,
                                                  coupled_csr=_GEIGER_COMPONENTS ** 2 * system.poisson_csr),
                                  _GEIGER_COMPONENTS, (1.0 + re_solves) * iterations, (1.0 + re_solves) * kept,
                                  10 * iterations, per_step, ()))
    parts.append(small_signal_time(context, components * system.sites, system.coupled_csr,   # frequency_response
                                   system.fill_scale, 1.0 / _planned_systems(context)))
    estimate = te.combine(parts)
    if ports and transient:   # the steps the corners of the circuit's sources add
        substeps, unpriced = circuit_substep_item(estimate, context.physics_spec, settings_values,
                                                  context.count('duration'), context.count('step_duration'),
                                                  context.parameters)
        estimate = te.combine((estimate, te.TimeEstimate(() if substeps is None else (substeps,),
                                                         not_estimated=unpriced),
                               transient_dt_limit(settings_values)))
    return estimate


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    """GUI text of the discretisation on mesh_kind (no extra problems: validation covers the linear solver)."""
    if mesh_kind == TRIANGLE_MESH:
        return ('Charge and current balance in small cells around the triangle corners, with currents along every '
                'triangle edge that stay accurate across steep density changes (linear elements; curved outlines '
                'become straight segments between nodes). Every setting except the quantum correction works here, and '
                'every feature except '
                'trap-assisted tunnelling, thermionic emission, Schottky contacts, light emission and non-local '
                'tunnelling; the linear solver must be the direct solver on the '
                'CPU or cuDSS on the GPU.', [])
    if mesh_kind == TETRAHEDRON_MESH:
        return ('Charge and current balance in small cells around the tetrahedron corners (each cell bounded by the '
                'planes halfway along its edges, through the element circumcentres), with currents along every edge '
                'that stay accurate across steep density changes (curved outlines become flat faces). The builtin '
                'mesher (cubes split into six tetrahedra) is always admissible; swept prisms need a Delaunay '
                'footprint per material; a gmsh mesh may have obtuse elements, which give negative edge '
                'coefficients (a run warning) or a refused node. Every setting except the quantum correction works '
                'here, and every feature except '
                'trap-assisted tunnelling, thermionic emission, Schottky contacts, light emission, non-local '
                'tunnelling and the semiconductor probe; no EM couplings; permittivity anisotropic only on '
                "axis-aligned edges (a rough approximation elsewhere, with model_check 'warning'); "
                'the linear solver must be the direct solver on the CPU or cuDSS on the GPU.',
                [])
    return ('Charge and current balance in each rectangular cell, with face currents that stay accurate across steep '
            'density changes.', [])


# ---- texts ----
_DESCRIPTION = (
    'Stationary drift-diffusion per unit z length (or axisymmetric, setting geometry; in a 3D model on the voxels of '
    'a tensor mesh or the nodes of a tetrahedron mesh, with x, y and z faces, eps_dc_zz, the extra outputs E_z, J_z, '
    'Jn_z, Jp_z and contact currents in A / gate charges in C; no cusolver_qr), finite volumes on the '
    'physical window: Poisson -div(eps0 eps_dc grad psi) = q (p - n + N_D+ - N_A-) and continuity div J_n = q (R - '
    'G), div J_p = q (G - R) with Scharfetter-Gummel face currents (D = mu V_T; settings statistics boltzmann / '
    'fermi_dirac with the degeneracy factor in the drift term, incomplete_ionization, band_model intrinsic_density / '
    'band_edges for heterojunctions as graded bands), solved fully '
    'coupled by Newton with sparse direct solves. psi (output V) is referred to the intrinsic level, equilibrium '
    'Fermi level at 0 V: neutral n-type silicon at 1e22 1/m^3 has V = V_T asinh(N_D / 2 n_i) = +0.36 V, an ohmic '
    'contact adds its voltage. Cells with n_intrinsic > 0 are semiconductor, the others insulators (Poisson only, '
    'e.g. oxide or air). Outer faces are insulating (zero normal D and current); a symmetry feature makes them model '
    'mirror planes (a half device: fields unfold, contact currents and gate charges reaching the plane count twice). '
    'At least one ohmic or schottky_contact (metal barrier: thermionic emission, optional image-force lowering and '
    'thermionic-field emission); contact cells hold their equilibrium (neutral, or the metal barrier) also in a '
    'transient: no contact charge storage (a coupled lattice temperature that moves changes their densities: this '
    'charge joins the conduction current), so the displacement current of a contact is that of its held face. '
    'Recombination: SRH (mid-gap trap) + radiative + Auger features; generation: generation features + the coupled '
    'slot. Each solve continues from the last solution, ramping voltages (max_bias_step) and generation, the first '
    'from equilibrium; a failed step is halved, a solve that cannot converge raises. Outputs: J = Jn + Jp (face '
    'currents averaged to the centres), phi_n = V - V_T ln(N / n_i), phi_p = V + V_T ln(P / n_i) (Boltzmann '
    'homojunction; in general the levels of the statistics), E_c / E_v band edges [eV] (0 unless the models read the '
    'densities of states), space_charge q (P - N + N_D+ - N_A-) + bulk_traps (the whole free charge in '
    'the volume, the source of the Poisson equation without the polarisation; interface_charge and '
    'interface_traps are charge per area and not in it: scalar trapped_charge_<feature> of the traps), '
    'recombination R (0 in contacts and insulators); all '
    'edge-extended into an EM PML ring. Contact '
    'currents are summed over the whole device (Ramo-Shockley weights), not only next to the contact, where a small '
    'current is lost between huge drift and diffusion parts: a low bias keeps its digits, and a run warning says when '
    'the numerical error still exceeds 1 % of the current. '
    'Optics: semiconductor_em_plasma_dispersion (carriers -> EM index contribution) and em_semiconductor_generation '
    '(absorption -> G), iterated by a stationary study; with em_fdfd_nonlinear '
    'em_semiconductor_two_photon_generation (one pair per two photons -> G) and semiconductor_em_free_carriers (N, P '
    '-> index and loss per wavelength), iterated by a nonlinear_frequency_domain study. frequency_response study: small-signal AC analysis about the '
    'DC solution, (J + j omega M) dx = b per frequency (J the Newton Jacobian, M the carrier storage; ionisation '
    'instantaneous, Poisson quasi-static) driven by the ac_voltage of a contact or gate, one complex LU per frequency '
    'on the linear solver; the small_signal_admittance feature gives Y = G + j omega C (fields stay the DC ones). '
    'Noise in the same study: device_noise gives the thermal, shot, generation-recombination and 1/f noise of a '
    'terminal current, dopant_spread the threshold spread from random dopants. '
    'Single-photon avalanche diodes: geiger_mode gives the avalanche trigger probabilities, dark count rate, detection '
    'probability and breakdown voltage on a steady state above breakdown solved without impact_ionization. '
    'Light: light_emission makes selected layers an LED, an optical amplifier or a laser (spontaneous and stimulated '
    'emission with a gain law or table, one guided mode, tensor meshes; in 3D also with the light changing along the '
    'device, in 3D and axisymmetric models a resonator laser); quantum_well gives such layers the subbands, gain and '
    'emission of quantum wells computed from their composition and thickness. '
    'Solar cells and photodiodes: illumination absorbs sunlight (AM1.5G), a black body, a table or a laser behind a '
    'flat face; ohmic_contact with velocity_n / velocity_p recombines carriers at a finite speed (back surface field). '
    'Heterojunctions: graded bands, or thermionic_emission (Richardson flux on abrupt band-offset faces, tensor '
    'meshes). Quantum confinement: quantum_correction density_gradient adds quantum potentials to the band edges next '
    'to insulators and in thin layers (outputs Lambda_n, Lambda_p; tensor meshes; fully coupled, also in the '
    'small-signal, transient and circuit solves). '
    'Surfaces: interface_charge (fixed charge of an oxide), surface_recombination (velocities S_n, S_p) and '
    'interface_traps (levels with their own occupation: charge, recombination and delay in the stationary, '
    'small-signal and transient solves) on the faces to an insulator or the outer boundary. '
    'Traps in the volume: bulk_traps (charge kept for long times, filled by carriers, emptied by heat, light or a strong '
    'field; material lifetimes recombine without charge). '
    'Stress: the coupling solid_semiconductor_stress takes the stress of a solid_mechanics physics on the same planar '
    'triangle mesh and gives band edge shifts (deformation potentials), a direction-dependent mobility '
    '(piezoresistance) and the polarisation charge of nitrides. '
    'Magnetic field: hall_effect on triangles and tetrahedra (Hall mobilities of both carriers, any size of mu B). '
    'LIMITS: no tunnelling through a heterobarrier, mobility models: doping (Arora / Masetti / Caughey-Thomas) '
    'and high-field saturation along faces, Lombardi surface mobility with a lagged normal field (no d mu / d E_perp '
    'in the Jacobian or the AC analysis), impact ionisation and local '
    'band-to-band tunnelling (Hurkx or Kane) edge-based on tensor meshes and element-based on triangles and '
    'tetrahedra, '
    'trap-assisted tunnelling (Hurkx field-enhanced SRH) on tensor meshes only, non-local band-to-band '
    'tunnelling (WKB two-band paths along one grid axis, tensor meshes; lagged like the Schottky '
    'thermionic-field factor and the surface_mobility normal field: no frequency_response and no transient time '
    'stepping with them), no impurity-band transition, no hot carriers (carriers at the lattice temperature). '
    'Temperature: one uniform temperature (setting temperature); temperature_laws scales the 300 K material values to '
    'it. Self-heating: the couplings semiconductor_heat_dissipation (heat source) and heat_semiconductor_temperature '
    '(local lattice temperature: V_T, n_i, gap and mobilities per cell, thermal diffusion J_n = mu_n (n grad E_c + '
    'grad(n k T) - n k T grad ln N_c300), i.e. thermopowers -+(k / q)(5/2 - eta), exact Scharfetter-Gummel form), '
    'iterated by a stationary study; Schottky contacts and thermionic_emission faces take the temperature of each '
    "side. In a time_dependent study time_stepping 'transient' keeps its history: the temperature moves linearly from "
    'the last value heat delivered to the new one over the next coupling interval, and heat gets the mean power of '
    'the steps. frequency_response: the isothermal small signal at the temperature heat computes '
    'as the background; it refuses the dissipation coupling (it feeds nothing back into the background). '
    'One cell across (size_y = the cell size, one cell high) is a 1D device, the fast way for a diode or a layer stack: '
    'current per area = current / size_y. '
    "Time: time_stepping 'quasi_static' (default) re-solves the steady state in a time_dependent study when an input "
    "changed, which needs another physics that steps in time: for a series of steady states (a current-voltage curve) "
    "sweep the voltage in a stationary study; 'transient' integrates carrier continuity d(n - N_D+)/dt, d(p - N_A-)/dt (Poisson quasi-static, "
    'ionisation instantaneous) by BDF2 / BDF1 / TR-BDF2 with adaptive steps of at most time_step from the steady '
    'state at the study start; contact / gate voltages and generation follow waveforms (step, pulse, sine) or '
    'expressions of t; transient_current gives conduction + displacement terminal currents per step (Kirchhoff to '
    'the Newton tolerance), transient_probe V / N / P at a point. '
    "External circuit: contacts and gates with drive 'circuit' take their voltage from the netlist of an "
    'external_circuit (X<name> n+ n- <feature>; one common n-, the 0 V of the device; planar 2D: setting thickness '
    'gives the amperes), solved with the nonlinear device: the DC operating point, every stage of the transient (from '
    'the operating point at the start time, no IC=; circuit_probe records a voltage or current) and the '
    'frequency_response about the operating point (D / S / M / Q / J linearised there), where small_signal_response gives the response of '
    'a circuit voltage or contact current and its 3 dB bandwidth to the AC sources, ac_voltage and modulated '
    'generation (ac_factor, ac_generation_factor). A circuit-driven terminal must reach every mirror plane of the model. '
    'Needs about 1-3 cells per Debye '
    'length sqrt(eps V_T / (q N)) near junctions (13 nm at 1e23 1/m^3). Triangle meshes: box method on the P1 nodes '
    '(edge-averaged elements, curved outlines faceted); a node takes the volume-weighted mean of its semiconductor '
    'elements (a junction on element edges has mixed doping at its nodes); a contact holds every node of its '
    'semiconductor elements, a gate every node of its elements; V, N, P, phi_n / phi_p are nodal (linear across an '
    'insulator element next to the semiconductor), E and J per element; non-Delaunay edges (negative coefficient, '
    'e.g. obtuse triangles at an interface) give one run warning. Tetrahedron meshes: the same box method with the '
    'circumcentric (Voronoi) dual of each element (signed facet areas and node shares, x the element eps or '
    'mobility); a node with dual volume <= 0, or with a semiconductor share <= 0 at a semiconductor element, is '
    'refused, negative summed edge coefficients warn once; exact on the builtin Kuhn split (the tensor finite-volume '
    'scheme), gmsh meshes may be obtuse; no trap-assisted tunnelling, thermionic emission, light_emission, '
    'schottky_contact, non-local tunnelling, transient_probe or EM couplings (transient time '
    'stepping and transient_current run, on the same Newton core); unequal eps_dc components only where every weighted '
    'edge is axis-aligned. Linear solver: host '
    'SuperLU or cuDSS (cusolver_qr: '
    'tensor only), MUMPS or PARDISO; Automatic = cuDSS on the GPU backend with nvmath-python, PARDISO (pydiso) or '
    'MUMPS on the CPU backend by the unknowns of the coupled system (a Jacobian either refuses '
    'switches the run to host '
    'SuperLU, with a warning), else host SuperLU; cudss_mixed falls back to double when float64 refinement misses '
    '1e-12; MUMPS / PARDISO as a chosen back end raise on a refusal.')
_SLOT_DOCS = {GENERATION_SLOT: ('1/(m^3 s)', 'Pair generation G (field generation) written by '
                                             'em_semiconductor_generation (absorbed power / photon energy) or '
                                             'em_semiconductor_two_photon_generation (two photons per pair), added to '
                                             'generation_ext; free semiconductor cells only.'),
              LATTICE_TEMPERATURE_SLOT: ('K', 'Absolute local lattice temperature written by '
                                              'heat_semiconductor_temperature (heat T); needs temperature_laws, '
                                              'replaces the setting temperature (no output field: see heat T).'),
              **STRESS_SLOT_DOCS}
_CONTACT_RESULT = (
    "Result 'table', one row [feature, voltage, current, electron_current, hole_current] (units '', V, A/m x 3; A "
    'when axisymmetric) and the same extras: the current out of the contact into the device (positive = '
    'conventional current leaving the contact), the weighted sum of the electron and hole flow over the whole device, free '
    'of the round-off at the contact; the minority carrier from the faces of the contact, the majority carrier the '
    'rest. Extras: current_gross (drift + diffusion parts at the contact), current_error (estimated numerical error; '
    "above 1 % of the current a run warning). Under a mirror plane of the model the unfolded structure's, x 2 per plane "
    'its held cells (nodes) reach.')


_CAUGHEY_THOMAS_PARAMS = ('mu_min', 'mu_max', 'reference_doping', 'alpha')
_CAUGHEY_THOMAS_UNITS = {'mu_min': 'm^2/(V s)', 'mu_max': 'm^2/(V s)', 'reference_doping': '1/m^3', 'alpha': '1'}
_CAUGHEY_THOMAS_LABELS = {'mu_min': 'minimum mobility', 'mu_max': 'maximum mobility',
                          'reference_doping': 'reference doping', 'alpha': 'exponent'}


def _caughey_thomas_params():
    """mu_min / mu_max / reference_doping / alpha per carrier (_n, _p; silicon defaults), visible for caughey_thomas."""
    params = []
    for suffix, carrier, word in (('n', 'electron', 'Electron'), ('p', 'hole', 'Hole')):
        for name, default in zip(_CAUGHEY_THOMAS_PARAMS, CAUGHEY_THOMAS_SILICON[carrier]):
            params.append(Param(f'{name}_{suffix}', 'float', default,
                                label=f'{word} {_CAUGHEY_THOMAS_LABELS[name]}', unit=_CAUGHEY_THOMAS_UNITS[name],
                                min=0.0, min_exclusive=name != 'mu_min',
                                visible_if=(('model', (CAUGHEY_THOMAS,)),),
                                help=f'{_CAUGHEY_THOMAS_LABELS[name].capitalize()} of mu = mu_min + (mu_max - mu_min) / '
                                     f'(1 + (N / N_ref)^alpha), {carrier}s; default silicon (Caughey and Thomas '
                                     '1967, 300 K; scaled by (T / 300 K)^-exponent with temperature_laws).',
                                tip=f'{word} {_CAUGHEY_THOMAS_LABELS[name]} of the Caughey-Thomas doping model.'))
    return tuple(params)


_AC_VOLTAGE_PARAM = Param(
    'ac_voltage', 'float', 0.0, label='AC voltage', unit='V',
    help='Small-signal drive amplitude (phase 0, exp(+j omega t)) of a frequency_response study, which linearises the '
         'DC solution at the voltage above; 0 = AC ground. The admittance is linear in it (any non-zero value, e.g. '
         f'1). Ignored by the other studies; one driven terminal per {ADMITTANCE_FEATURE.name}.',
    tip='Amplitude of the small AC voltage of a frequency response study; 0 holds the terminal at AC ground.',
    visible_if=VOLTAGE_DRIVEN)


def _features():
    return (
        FeatureType('doping_dependent_mobility', 'Doping-dependent mobility', 'domain_condition', 'domain',
                    params=(Param('model', 'choice', ARORA, label='Model', choices=DOPING_MOBILITY_MODELS,
                                  choice_labels=((CAUGHEY_THOMAS, 'Caughey-Thomas (own parameters)'),
                                                 (ARORA, 'Arora (silicon, temperature-scaled)'),
                                                 (MASETTI, 'Masetti (silicon, As / B)')),
                                  help="Low-field mobility of the total doping N = N_D + N_A (doping features). "
                                       "'arora': Arora, Hauser and Roulston 1982 silicon, mu = mu_min tn^-0.57 + mu_d "
                                       'tn^-2.33 / (1 + (N / (N_ref tn^2.4))^(0.88 tn^-0.146)), tn = T / 300 K '
                                       '(electrons mu_min 88, mu_d 1252 cm^2/Vs, N_ref 1.26e17 cm^-3; holes 54.3, 407, '
                                       "2.35e17). 'masetti': Masetti, Severi and Solmi 1983 silicon (As electrons, B "
                                       "holes; lattice term (T / 300 K)^-2.5 / -2.2). 'caughey_thomas': mu_min + "
                                       '(mu_max - mu_min) / (1 + (N / N_ref)^alpha) with the parameters below (silicon '
                                       'defaults at 300 K; temperature_laws applies the material mobility exponents).',
                                  tip='Formula for how the mobility falls with the doping density; Arora and Masetti '
                                      'are silicon fits, Caughey-Thomas takes your own parameters.'),
                            *_caughey_thomas_params()),
                    summary='Replaces the material mobilities of the selected semiconductor domains by a function of '
                            'the local doping (Arora, Masetti or Caughey-Thomas).',
                    description='Sets mobility_n and mobility_p of the selected semiconductor cells (triangles: '
                                'elements) from the total doping N_D + N_A of the doping features there, at the '
                                'lattice temperature, replacing the material values (a later feature takes shared '
                                'cells). The doping, not the carriers, is read: no Newton coupling. Combines with '
                                'field_dependent_mobility (the low-field mu0 of the face).',
                    apply=_apply_doping_mobility, grids=_ALL_GRIDS),
        FeatureType('field_dependent_mobility', 'Field-dependent mobility', 'domain_condition', 'domain',
                    params=(Param('saturation_velocity_n', 'float', 1.07e5, label='Electron saturation velocity',
                                  unit='m/s', min=0.0, min_exclusive=True,
                                  help='v_sat,n; silicon 1.07e5 (Canali 1975, 300 K), GaAs ~7.7e4 (no negative '
                                       'differential mobility).',
                                  tip='Largest drift speed of electrons in a strong field; silicon about 1e5 m/s.'),
                            Param('saturation_velocity_p', 'float', 8.37e4, label='Hole saturation velocity',
                                  unit='m/s', min=0.0, min_exclusive=True,
                                  help='v_sat,p; silicon 8.37e4.',
                                  tip='Largest drift speed of holes in a strong field.'),
                            Param('beta_n', 'float', 1.109, label='Electron exponent', unit='1', min=1.0,
                                  help='beta of mu = mu0 / (1 + (mu0 E / v_sat)^beta)^(1 / beta); silicon electrons '
                                       '1.109 (Canali et al. 1975 at 300 K; 2 is a common simplification).',
                                  tip='Sharpness of the transition to the saturated speed for electrons.'),
                            Param('beta_p', 'float', 1.213, label='Hole exponent', unit='1', min=1.0,
                                  help='beta for holes; silicon 1.213 (Canali et al. 1975 at 300 K).',
                                  tip='Sharpness of the transition to the saturated speed for holes.')),
                    summary='Lets the electron and hole drift speeds saturate in strong electric fields '
                            '(Caughey-Thomas high-field mobility).',
                    description='mu = mu0 / (1 + (mu0 E / v_sat)^beta)^(1 / beta) on every face (triangles: edge) '
                                'between two cells (nodes) of the selection, mu0 the face low-field mobility '
                                '(material or doping_dependent_mobility) and E = |psi_hi - psi_lo| / the face distance '
                                '(edge length): the electric field along the face, so the drift current of a uniform '
                                'bar saturates exactly; in Newton (exact Jacobian). The diffusion part scales with the '
                                'same factor (D = mu V_T). A face with one site outside keeps mu0; triangles: a node '
                                'saturates when all its semiconductor elements are selected (their mean v_sat, beta).',
                    apply=_apply_field_mobility, grids=_ALL_GRIDS),
        SURFACE_MOBILITY_FEATURE,
        HALL_FEATURE_TYPE,
        FeatureType('doping', 'Doping', 'domain_condition', 'domain',
                    params=(Param('donors', 'float', 0.0, label='Donor density', unit='1/m^3', min=0.0,
                                  field_dependent=True, follows_parameters=True,
                                  help='Donors N_D (1e22 = 1e16 cm^-3), all ionised unless the setting '
                                       'incomplete_ionization; e.g. a Gaussian implant profile in x, y. A uniform value '
                                       'follows reuse_build (then starts cold from equilibrium).',
                                  tip='Density of donor atoms (n-type doping) per cubic metre; 1e22 equals 1e16 '
                                      'per cubic centimetre.'),
                            Param('acceptors', 'float', 0.0, label='Acceptor density', unit='1/m^3', min=0.0,
                                  field_dependent=True, follows_parameters=True,
                                  help='Acceptors N_A (ionisation as donors); follows reuse_build as donors.',
                                  tip='Density of acceptor atoms (p-type doping) per cubic metre.')),
                    summary='Adds donor and / or acceptor doping to the selected domains. Several doping features '
                            'add up.',
                    description='Adds N_D and N_A to the doping of the selected cells (features add; fully ionised '
                                'unless the setting incomplete_ionization; ignored in insulators). A step between features is an abrupt junction on cell edges '
                                '(triangles: the nodes there take the mean of both sides).',
                    apply=_apply_doping, grids=_ALL_GRIDS),
        PROFILE_FEATURE,
        FeatureType('ohmic_contact', 'Ohmic contact', 'domain_condition', 'domain',
                    params=(DRIVE_PARAM,
                            Param('voltage', 'float', 0.0, label='Voltage', unit='V', follows_parameters=True,
                                  time_dependent=True, visible_if=VOLTAGE_DRIVEN,
                                  help='Applied voltage (Fermi level at -voltage in energy); follows reuse_build; may '
                                       'be an expression of time t (the waveform base).',
                                  tip='Voltage applied to the contact.'),
                            _AC_VOLTAGE_PARAM) + waveform_params('voltage', 'V', 'contact voltage', VOLTAGE_DRIVEN)
                    + CONTACT_VELOCITY_PARAMS,
                    result_kind='table',
                    summary='Turns the selected semiconductor cells into an ohmic contact at a fixed voltage and '
                            'reports the current through it, per metre of depth (of the whole ring when '
                            'axisymmetric). Ideal, or with a surface recombination velocity.',
                    description='Holds every selected semiconductor cell (other selected cells stay insulators) at '
                                'charge-neutral equilibrium with its own doping, shifted by the voltage (Boltzmann, '
                                'full ionisation: n p = n_i^2, n - p = N_D - N_A, V = voltage + V_T asinh((N_D - N_A) / '
                                '2 n_i); else the neutrality of the carrier models), at the cell centres '
                                '(the drop starts at the outermost held centres). A later contact or gate takes shared '
                                f'cells (validation warns). {CONTACT_VELOCITY_TEXT}'
                                "drive 'circuit': the external_circuit sets the voltage, "
                                f'which the table then reports. {_CONTACT_RESULT}',
                    apply=_apply_contact, result=_contact_result, validate=validate_ohmic_contact, grids=_ALL_GRIDS),
        FeatureType('gate', 'Gate', 'domain_condition', 'domain',
                    params=(DRIVE_PARAM,
                            Param('voltage', 'float', 0.0, label='Voltage', unit='V', follows_parameters=True,
                                  time_dependent=True, visible_if=VOLTAGE_DRIVEN,
                                  help='Applied gate voltage; follows reuse_build; may be an expression of time t (the '
                                       'waveform base).',
                                  tip='Voltage applied to the gate electrode.'),
                            Param('work_function_difference', 'float', 0.0, label='Work-function difference',
                                  unit='V',
                                  help='phi_ms: gate work function minus the intrinsic-level work function of the '
                                       'semiconductor (electron affinity + E_g / 2 q). 0 = mid-gap gate; n+ '
                                       'polysilicon on silicon ~ -0.56, p+ ~ +0.56. Referred to the intrinsic level, '
                                       'not the Fermi level: the flat-band voltage (= the textbook work-function '
                                       'difference) is phi_ms + V_bulk, V_bulk = V_T asinh(net doping / 2 n_i) '
                                       '(p-type silicon at N_A = 1e23 1/m^3: -0.42 V). band_model band_edges: gate work '
                                       'function minus the setting reference_work_function.',
                                  tip='Work function of the gate minus that of the undoped semiconductor; zero for '
                                      'a gate whose Fermi level lies mid-gap, about -0.56 V for n-type polysilicon '
                                      'on silicon.'),
                            _AC_VOLTAGE_PARAM) + waveform_params('voltage', 'V', 'gate voltage', VOLTAGE_DRIVEN),
                    result_kind='table',
                    summary='Turns the selected insulating domains into a gate electrode at a fixed voltage and reports '
                            'its charge, as in a metal-oxide-semiconductor capacitor or modulator.',
                    description='Holds every selected cell at V = voltage - work_function_difference (an ideal '
                                'conductor: the value sits on its faces). The cells must be insulating (n_intrinsic '
                                '0; run error otherwise): put the gate on an oxide. No current flows into a gate. '
                                "Result 'table', one row [feature, voltage, charge] (units '', V, C/m; C when "
                                'axisymmetric) and the extras voltage and charge: the free charge on the gate, its '
                                'outward D flux; x 2 per mirror plane of the model its cells (nodes) reach. drive '
                                "'circuit': the external_circuit sets the voltage; the gate takes its displacement "
                                'current from it, none in the DC operating point.',
                    apply=_apply_gate, result=_gate_result, validate=validate_terminal_drive, grids=_ALL_GRIDS),
        FeatureType('auger_recombination', 'Auger recombination', 'domain_condition', 'domain',
                    params=(Param('electron_coefficient', 'float', 2.8e-43, label='Electron Auger coefficient',
                                  unit='m^6/s', min=0.0,
                                  help='C_n (eeh process); silicon 2.8e-43 (2.8e-31 cm^6/s), GaAs ~1e-42.',
                                  tip='Strength of three-carrier recombination driven by electrons; matters at high '
                                      'carrier densities (heavy doping, strong injection).'),
                            Param('hole_coefficient', 'float', 9.9e-44, label='Hole Auger coefficient',
                                  unit='m^6/s', min=0.0,
                                  help='C_p (ehh process); silicon 9.9e-44 (9.9e-32 cm^6/s).',
                                  tip='Strength of three-carrier recombination driven by holes.')),
                    summary='Adds Auger (three-carrier) recombination in the selected domains, important in heavily '
                            'doped regions and under strong injection (LEDs, solar cells, forward-biased diodes).',
                    description='Sets the Auger coefficients of the selected semiconductor cells (a later feature '
                                'takes shared cells; unselected cells have none): R_Auger = (C_n N + C_p P) (N P - '
                                'n_i^2) adds to the recombination. Constants per feature, no x, y (float32 subnormal, '
                                'so no material property); triangles: a node takes the semiconductor-volume mean.',
                    apply=_apply_auger, grids=_ALL_GRIDS),
        FeatureType(_SYMMETRY_FEATURE, 'Symmetry', 'boundary_condition', 'boundary', allow_interior=False,
                    summary='Makes the selected domain edges mirror planes, so only half (or a quarter) of a device '
                            'that is the same on both sides of them needs to be drawn.',
                    description='Even mirror plane on outer faces (x_lo ... y_hi): the face is insulating (zero '
                                'normal D, electron and hole current, as an unreferenced face, so the solve is '
                                'unchanged) and becomes a model mirror plane (core.mirror): fields unfold V, N, P, '
                                'phi_n, phi_p, doping, space charge and rates even across it (the normal E / J '
                                'components odd, the tangential ones even; Unfold mirror planes, '
                                'Results.field(unfold=True)), field derived values reaching it add the signed image '
                                '(the unfolded device: even fields integrate x 2, odd ones to 0; max / min include '
                                'the image), and the current of an ohmic contact '
                                '/ the charge of a gate whose held cells (triangle meshes: nodes) reach the plane is '
                                'the unfolded one: x 2 per such plane (table results and scalar outputs; a contact off '
                                'the plane keeps its own value, its image is another contact). Doping, generation, '
                                'contacts and gates on the plane are mirrored with it (a contact across the plane is '
                                'drawn as its half). Errors: the x_lo axis of geometry axisymmetric (its r < 0 side '
                                'unfolds without a feature; the ring weights already count the revolution) and its x_hi '
                                'cylinder (no mirror image), polar domains, another '
                                'physics with mirror bc settings (EM) that does not set the face symmetric / '
                                'antisymmetric, parity_sectors (no odd drift-diffusion mirror feature).',
                    validate=_validate_symmetry, grids=_ALL_GRIDS),
        FeatureType('generation', 'Generation', 'domain_condition', 'domain',
                    params=(Param('rate', 'float', 1e27, label='Generation rate', unit='1/(m^3 s)', min=0.0,
                                  field_dependent=True,
                                  help='Electron-hole pairs, e.g. G0 * exp(-alpha * (y0 - y)) for light entering from '
                                       'the top. 1 W/m^2 absorbed at 1.55 um is 7.8e18 pairs / (m^2 s).',
                                  tip='Number of electron-hole pairs created per cubic metre and second, for '
                                      'example by absorbed light.'),
                            Param('time_factor', 'float', 1.0, label='Time factor', unit='1', time_dependent=True,
                                  help='Factor of the rate in time (the waveform base): a number or an expression of '
                                       't, e.g. exp(-t / 1e-9); 1 = the rate as given.',
                                  tip='Multiplies the rate; may change in time.'), AC_FACTOR_PARAM) + waveform_params(
                                      'time_factor', '1', 'generation factor'),
                    summary='Creates electron-hole pairs at a given rate throughout the selected domains, for example '
                            'to mimic absorbed light.',
                    description='Adds rate x time factor (shaped by the waveform) to generation_ext on the selected '
                                'cells (features and the coupled slot add); acts on free semiconductor cells only. A '
                                "time-varying factor is evaluated at every transient stage (time_stepping 'transient') "
                                'or at each step time (quasi_static). frequency_response: ac_factor x rate is '
                                'modulated about the DC rate x time factor.',
                    apply=_apply_generation, validate=validate_waveform, grids=_ALL_GRIDS),
        IMPACT_FEATURE,
        GEIGER_FEATURE,
        TUNNELING_FEATURE,
        TRAP_TUNNELING_FEATURE,
        THERMIONIC_FEATURE,
        ADMITTANCE_FEATURE,
        RESPONSE_FEATURE,
        PROBE_FEATURE,
        CURRENT_FEATURE,
        schottky_feature(_contact_result, _AC_VOLTAGE_PARAM),
        NONLOCAL_TUNNELING_FEATURE,
        LIGHT_FEATURE,
        LIGHT_PROFILE,
        BULK_TRAP_FEATURE,
        PYROELECTRIC_POLARIZATION_FEATURE,
        ILLUMINATION_FEATURE,
    ) + SURFACE_FEATURES + NOISE_FEATURES + QUANTUM_WELL_FEATURES + circuit_features()


_FIELD_INFOS = tuple(SEMICONDUCTOR_FIELD_INFOS.values())
_UNSET_VALUES = (
    permittivity_unset(('ohmic_contact', 'gate', 'schottky_contact')),
    UnsetValue('carrier lifetime', ('lifetime_n', 'lifetime_p'), 'it counts as 1e-6 s',
               'Set lifetime (silicon 1e-9 heavily doped to 1e-3 float zone); lifetime = 1e-6 says that this value is '
               'meant.', covered_by=('ohmic_contact', 'gate', 'schottky_contact'),
               concerns=lambda vctx, material, properties, poles: evaluates_to(
                   properties.get('n_intrinsic'), vctx.parameters, lambda value: value > 0.0)),
)

DRIFT_DIFFUSION = PhysicsType(
    name=DRIFT_DIFFUSION_TYPE_NAME,
    label='Semiconductor (drift-diffusion)',
    default_instance_name='semiconductor',
    family='',
    group='electrical',
    spaces_2d=('planar', 'cross_section', 'axisymmetric'),
    space_settings=AXISYMMETRIC_SPACE_SETTINGS,
    description=_DESCRIPTION,
    summary='Electrons and holes in a semiconductor device in steady state or in time: doping, contacts, junction '
            'fields and currents, light-generated carriers, switching transients. Can change the refractive index of '
            'a wave physics.',
    settings=_SETTINGS,
    features=_features(),
    grids=_ALL_GRIDS,   # triangles: FEMDriftDiffusionPhysics (solver_fem.py); tetrahedra: solver_tet.py
    mesh_method=_mesh_method,
    material_properties=_MATERIAL_PROPERTIES,
    unset_values=_UNSET_VALUES,
    material_schema=SEMICONDUCTOR_SCHEMA,
    optional_material_schema={**OPTIONAL_SEMICONDUCTOR_SCHEMA, **OPTIONAL_STRESS_SCHEMA, **OPTIONAL_PYROELECTRIC_SCHEMA},
    state_fields=_FIELD_INFOS,
    output_fields=_FIELD_INFOS + tuple(SEMICONDUCTOR_3D_FIELD_INFOS.values())   # E_z, J_z, Jn_z, Jp_z: 3D only
    + tuple(QUANTUM_FIELD_INFOS.values())   # Lambda_n, Lambda_p: with quantum_correction only
    + tuple(TRIGGER_FIELD_INFOS.values())    # with geiger_mode only
    + tuple(BULK_TRAP_FIELD_INFOS.values()),   # with bulk_traps only
    dimensions=(2, 3),   # 3D: DriftDiffusionSystem3D on a tensor Domain3D, TetDriftDiffusionSystem on tetrahedra
    source_slots=_SLOT_DOCS,
    supported_studies=(STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FREQUENCY_RESPONSE_STUDY),
    default_study={'type': STATIONARY_STUDY},
    uses_dispersion=False,
    create=_create,
    validate=_validate_physics,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    steps_in_time=steps_in_time,   # time_stepping 'transient': dt_limit = time_step
    scalar_outputs=_scalar_outputs,
    scalar_outputs_help=_SCALAR_OUTPUTS_HELP,
    solver_roles={'linear': CUDSS_LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # host float64 system; output fields and EM coupling buffers on the Domain's xp
)


def _selftest_cases():
    """The drift_diffusion SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests_3d import THREE_D_SELFTEST_CASES
    from .selftests_backend import BACKEND_SELFTEST_CASES
    from .selftests_circuit import CIRCUIT_SELFTEST_CASES
    from .selftests_cudss import CUDSS_SELFTEST_CASES
    from .selftests_density_gradient import DENSITY_GRADIENT_SELFTEST_CASES
    from .selftests_fem import FEM_SELFTEST_CASES
    from .selftests_geiger import GEIGER_SELFTEST_CASES
    from .selftests_generation import GENERATION_SELFTEST_CASES
    from .selftests_interfaces import INTERFACE_SELFTEST_CASES
    from .selftests_library_materials import LIBRARY_MATERIAL_SELFTEST_CASES
    from .selftests_hall import HALL_SELFTEST_CASES
    from .selftests_light_emission import LIGHT_EMISSION_SELFTEST_CASES
    from .selftests_light_emission_3d import LIGHT_EMISSION_3D_SELFTEST_CASES
    from .selftests_doping_profiles import DOPING_PROFILE_SELFTEST_CASES
    from .selftests_noise import NOISE_SELFTEST_CASES
    from .selftests_quantum_well import QUANTUM_WELL_SELFTEST_CASES
    from .selftests_self_heating import SELF_HEATING_SELFTEST_CASES
    from .selftests_self_heating_transient import MOVING_TEMPERATURE_SELFTEST_CASES
    from .selftests_solar_cell import SOLAR_CELL_SELFTEST_CASES
    from .selftests_small_signal import SMALL_SIGNAL_SELFTEST_CASES
    from .selftests_statistics import STATISTICS_SELFTEST_CASES
    from .selftests_surface_mobility import SURFACE_MOBILITY_SELFTEST_CASES
    from .selftests_surface_states import SURFACE_STATES_SELFTEST_CASES
    from .selftests_tetrahedra import TETRAHEDRA_SELFTEST_CASES
    from .selftests_transient import TRANSIENT_SELFTEST_CASES
    from .selftests_tunneling import TUNNELING_SELFTEST_CASES
    return (BACKEND_SELFTEST_CASES + CUDSS_SELFTEST_CASES + FEM_SELFTEST_CASES + STATISTICS_SELFTEST_CASES
            + SMALL_SIGNAL_SELFTEST_CASES + GENERATION_SELFTEST_CASES + THREE_D_SELFTEST_CASES
            + INTERFACE_SELFTEST_CASES + SURFACE_MOBILITY_SELFTEST_CASES + TRANSIENT_SELFTEST_CASES
            + TUNNELING_SELFTEST_CASES + TETRAHEDRA_SELFTEST_CASES + LIBRARY_MATERIAL_SELFTEST_CASES
            + SELF_HEATING_SELFTEST_CASES + MOVING_TEMPERATURE_SELFTEST_CASES + CIRCUIT_SELFTEST_CASES
            + LIGHT_EMISSION_SELFTEST_CASES + LIGHT_EMISSION_3D_SELFTEST_CASES + DENSITY_GRADIENT_SELFTEST_CASES
            + QUANTUM_WELL_SELFTEST_CASES + SURFACE_STATES_SELFTEST_CASES + DOPING_PROFILE_SELFTEST_CASES
            + HALL_SELFTEST_CASES + NOISE_SELFTEST_CASES + GEIGER_SELFTEST_CASES
            + SOLAR_CELL_SELFTEST_CASES)


def register(registry):
    """The drift_diffusion type, then the selftest loader."""
    registry.register_physics(DRIFT_DIFFUSION)
    registry.register_selftests(_selftest_cases)
