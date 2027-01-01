"""Model-layer definition of the 'magnetic_fields_ac' physics type (time-harmonic eddy currents at one frequency on
tensor or triangle meshes: settings, coils with solid conductors, material vocabulary, validation, estimates, scalars)
plus its template
and selftests; shares the face / held-region features, mu_dc Params and validate_magnetic_common with
definition_magnetostatics. Imports no cupy at module level."""
import math
from dataclasses import replace

from .definition_homogenization import impedance_matrix_feature, laminated_core_feature, litz_coil_params
from ...core import time_estimate as te
from ...core.constants import C0, EPS0, TENSOR_MESH, TRIANGLE_MESH
from ...core.mirror import feature_mirror_faces, mirror_faces
from ...core.memory_estimate import (COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES, FLOAT32_BYTES, FLOAT64_BYTES,
                                     INT64_BYTES, MemoryEstimate, combine, diffusion_system_estimate, window_cell_count)
from ...core.solve_method import SolveMethod
from ...fem.diffusion import lagrange_entries_per_dof
from ...fem.magnetostatics import PLANAR_DEGREES
from ...fem.quadrature import triangle_rule
from ...model.definition_helpers import (AXISYMMETRIC_SPACE_SETTINGS, DISCRETIZATION_PARAM, DISCRETIZATION_SETTING,
                                         MAGNETIC_AC_LINEAR_ROLE, conducts, coupling_target, dof_map_bytes,
                                         element_order, element_term_ops, evaluates_to, is_axisymmetric,
                                         linear_host_direct_at, linear_solver_cudss, make_point_probe,
                                         material_follows_state, numpy_calls, on_triangles, optional_material_param,
                                         own_mirror_face_conflicts, plain_number, reports_model_checks, resolve_values,
                                         selected_material_data, static_permittivity_param, superlu_size_issues,
                                         validate_points_inside)
from ...model.definition_force import force_scalars_help, with_force_scalars
from ...model.definition_periodic import closed_axes
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, PhysicsType, feature_path
from ...solvers.direct_estimates import grid_fill, mesh_factor_entries, size_issue
from ...solvers.sparse_direct import RECYCLE_MAX_ITERATIONS, scipy_available
from ..circuit_feature import circuit_port_count, external_circuit_feature, validate_circuit_drive
from ..harmonic_direct import (FIELD_UPDATE_ITEM, HOST_BUILD_ITEM, REBUILD_ITEM, RECYCLED_ITEM, cudss_ldlt_items,
                               harmonic_direct_method, host_ldlt_factor_items)
from .ac_nonlinear import AC_NONLINEARITIES, EFFECTIVE_CURVE, NO_NONLINEARITY, SMALL_SIGNAL, TABLE_POINTS
from .circuit import CIRCUIT_DRIVE, COIL_RESULT_KEYS, CONDUCTORS, DRIVES, triangle_size_issue
from .definition_core_loss import CORE_LOSS_SCALARS_HELP, core_loss_feature, core_loss_scalar_names
from .definition_curie import CURIE_PARAMS
from .definition_london import (LAYER_LONDON_PARAM, LONDON_MATERIAL_PARAM, SUPERCONDUCTIVITY_PARAM,
                                kinetic_scalar_names, london_issues, london_memory_items, sets_london_depth)
from .displacement import DISPLACEMENT_SETTING, ELECTRICALLY_SMALL, NO_EFFECT_RATIO
from .definition_magnets import IGNORED_MAGNET_LAW_NO_REMANENCE
from .definition_motion2d import (lu_factor_scale, lu_not_estimated, motion_term_features,
                                 moving_conductor_feature_2d, moving_memory_items, moving_scalar_names,
                                 moving_time_items)
from .definition_magnetostatics import (A_TYPE_GEOMETRY_PARAM, BH_CURVE_PARAM, BOTH_2D_GRIDS, MAGNETOSTATICS_FEATURES,
                                        MAGNETOSTATICS_MATERIAL_PROPERTIES, MAGNETOSTATICS_TYPE_NAME, USE_LIBRARY_CURVE,
                                        anisotropic_saturation, apply_current_source, bh_curve_material_count,
                                        curve_material_issues, validate_magnetic_common)
from .definition_unset import AC_UNSET_VALUES
from .definition_windings import (harmonic_loss_scalar_names, harmonic_losses_feature, harmonic_time_estimate,
                                  winding_feature)
from .london import LONDON_ARRAY, SUPERCONDUCTIVITY_SETTING
from .materials import (BH_CURVE_PROPERTY, MAGNETIC_AC_SCHEMA, MAGNETIC_PROPERTY_ARRAYS, OPTIONAL_MAGNETIC_AC_SCHEMA,
                        NEGATIVE_LOSS_CONSEQUENCE, OPTIONAL_MAGNETIC_SCHEMA, REMANENCE_ARRAYS, SATURATION_ARRAY)
from .bem_exterior import BEM_EXTERIOR_AC_2D, enabled_exterior, exterior_build_time, exterior_solve_text
from .body_force import magnetic_force_feature
from .infinite_elements import INFINITE_ELEMENTS_2D_TRIANGLES, INFINITE_ELEMENTS_FEATURE
from .periodic import PERIODIC_FEATURE, apply_periodic_conditions, periodic_mesh_axes
from .saturation import ANDERSON_DEPTH
from .renderer import MAGNETIC_AC_FIELD_INFOS
from .selftests_ac import (BUSBAR_DESCRIPTION, BUSBAR_LABEL, NEEDLE_AC_DESCRIPTION, NEEDLE_AC_LABEL,
                           busbar_proximity_spec, flux_concentrator_needle_ac_spec)

MAGNETIC_AC_TYPE_NAME = 'magnetic_fields_ac'   # = selftests_ac.MAGNETIC_AC_TYPE_NAME (selftests never import this)
_SHARED_FEATURE_NAMES = ('magnetic_insulation', 'symmetry', 'external_field', 'fixed_potential',
                         'infinite_elements', 'thin_gap')
_SURFACE_LOSS_FEATURES = frozenset({'thin_layer', 'impedance_boundary'})   # scalar <feature>_loss each


# ---- settings ----
_FREQUENCY_PARAM = Param(
    'frequency', 'float', 50.0, label='Frequency', unit='Hz', min=0.0, min_exclusive=True, follows_parameters=True,
    help='omega = 2 pi f. One frequency per build: sweep it with a parameter (each value refactorises; a reused sweep '
         'build (reuse_build) follows a parameters-only value and keeps the factor plan). Skin depth delta = sqrt(2 / '
         '(omega mu0 mu_dc sigma_dc)): copper 9.3 mm at 50 Hz, 0.66 mm at 10 kHz, 66 um at 1 MHz; resolve delta with '
         '>= 3 cells near conductor surfaces. Quasi-static: no displacement current (sizes << c / f) unless the '
         'setting displacement_current is on.',
    tip='Frequency of the alternating currents and fields.\n\n'
        'Higher frequencies push the current to conductor surfaces (skin effect): copper about 9 mm deep at 50 Hz, '
        '0.7 mm at 10 kHz. Use cells smaller than that depth near conductors.')
_EFFECTIVE_ONLY = (('ac_nonlinearity', (EFFECTIVE_CURVE,)),)
# public: magnetic_fields_ac_3d shares these Param objects (its bias physics is magnetostatics_3d)
AC_NONLINEAR_SETTINGS = (
    Param('ac_nonlinearity', 'choice', NO_NONLINEARITY, label='Saturating materials', choices=AC_NONLINEARITIES,
          choice_labels=((NO_NONLINEARITY, 'Linear (ignore saturation)'),
                         (EFFECTIVE_CURVE, 'Effective permeability (large signal)'),
                         (SMALL_SIGNAL, 'Small signal around a static field')),
          help="How materials with saturation_polarization > 0 or a bh_curve enter the phasor solve. 'none': linear "
               "at mu_dc (the curves are ignored, warning). 'effective_curve': each saturating element takes the "
               'isotropic nu_eff = H0 / B1, B1 the fundamental of B(H0 sin wt) on its curve, at the H0 where B1 '
               'equals the local peak |B(t)| (major semi-axis of an elliptical field); a fixed point on ln nu_eff '
               '(settings nonlinear_*), one complex factorisation or recycled solve per iteration. Harmonics of B are '
               "not modelled: energy and losses are the fundamental's. 'small_signal': a small alternating field "
               'about the static field of bias_physics (solved first in the same stationary study, same mesh and '
               'geometry): the saturating elements take the differential tensor mu_d = mu_par b b^T + mu_perp (I - '
               'b b^T), mu_par = dB/dH, mu_perp = B/H at the static B (b its direction); triangle meshes only on 2D. '
               'Both: mu_dc_loss adds the loss tangent mu_dc_loss / mu_dc. Remanent magnets stay linear (recoil '
               'mu_dc).',
          tip='How magnetic materials with a saturation curve behave in the alternating field.\n\n'
              '- Linear: they keep their static permeability, saturation is ignored.\n'
              '- Effective permeability: strong alternating fields saturate them; the permeability follows the local '
              'field amplitude (repeated solves).\n'
              '- Small signal around a static field: a weak alternating field on top of a static field from another '
              'magnetostatic physics, for example a biased inductor; the permeability is the slope of the curve at '
              'that static field.'),
    Param('bias_physics', 'ref', None, label='Static field from physics', ref_kind='physics', optional=True,
          visible_if=(('ac_nonlinearity', (SMALL_SIGNAL,)),),
          help='The magnetostatics physics (2D, same triangle mesh and geometry; magnetic_fields_ac_3d: '
               'magnetostatics_3d on the same tetrahedra) whose static field B0 the small-signal solve linearises '
               'about. The stationary study solves it (and what feeds it through couplings) first, then this physics. '
               'Its mirror planes are the same model planes; either parity of B0 gives the same mirrored tensor.',
          tip='The static magnetic physics that sets the bias field, for example a magnet or a DC current. It must '
              'use the same mesh and is solved first.'),
    Param('nonlinear_tolerance', 'float', 1e-6, label='Effective permeability tolerance', unit='1', min=0.0,
          min_exclusive=True, visible_if=_EFFECTIVE_ONLY,
          help="Stop of the 'effective_curve' fixed point: the largest change of ln nu_eff over the saturating "
               'elements between iterations.',
          tip='How accurately the effective permeability is converged, as a relative change. Keep 1e-6.'),
    Param('nonlinear_max_iterations', 'int', 50, label='Effective permeability iteration limit', min=1,
          visible_if=_EFFECTIVE_ONLY,
          help='Per solve; each iteration is one complex solve (operator changed: recycled-factor GMRES or a new '
               'factorisation). An unconverged loop keeps its last iterate and logs a warning.',
          tip='Largest number of repeated solves for the effective permeability.\n\nA loop that reaches it keeps its '
              'unfinished result and logs a warning.'),
    Param('nonlinear_relaxation', 'float', 0.5, label='Effective permeability damping', unit='1', min=1.0 / 64.0,
          max=1.0, visible_if=_EFFECTIVE_ONLY,
          help=f'Mixing factor of the Anderson-accelerated fixed point (last {ANDERSON_DEPTH} iterates) on ln nu_eff.',
          tip='Fraction of each correction that is applied, between 0 and 1.\n\nKeep 0.5; lower it if the '
              'iteration does not settle.'),
)
# public: magnetic_fields_ac_3d shares the Param object (its help states both meshes' rules)
DISPLACEMENT_PARAM = Param(
    DISPLACEMENT_SETTING, 'bool', False, label='Displacement current',
    help='Off (default): magnetoquasistatic, eps_dc is not read. On: the eddy term takes the complex admittivity '
         'sigma_dc + j omega eps0 eps_dc (material eps_dc, unset = 1), J_total = (sigma_dc + j omega eps0 eps_dc) E: '
         'induction in weakly conducting or dielectric media (tissue, wet materials, ferrites with eps_dc 1e4 - 1e5 '
         'near dimensional resonance; inside such a body the wave is resolved: gamma^2 = j omega mu (sigma_dc + j '
         'omega eps0 eps_dc)). 2D (both meshes): exact within the 2D model, in every eddy-carrying cell / element, '
         'insulators (vacuum eps_dc = 1) included, so the solve is the full 2D wave equation inside the closed window '
         '(reflecting outer faces: box resonances, nothing radiates; not with a bem_exterior); stranded '
         'coils, laminated cores, held regions and the infinite-element layer carry none '
         '(eps_dc must stay 1 in that layer). 3D: only where sigma_dc > 0 '
         '(per axis; not in windings or laminated cores): in insulators the vector potential is fixed only by the '
         'gauge regularisation, and -omega^2 eps0 there would make the operator the full-wave curl-curl, singular on '
         'gradients near omega^2 eps0 = alpha; vacuum displacement in insulators is ignored and eps_dc != 1 on an '
         'insulator (sigma_dc = 0 on an axis) is an error (use em_fdfd_3d, the full-wave physics). The conductor '
         'surfaces then hold n . (sigma_dc + j omega eps0 eps_dc) E = 0 (the quasi-static air carries no current). '
         'Losses stay sigma_dc |E|^2 / 2 (real eps_dc: the displacement current is lossless); the scalar '
         'electric_energy (1/4) int eps0 eps_dc |E|^2 dV joins the outputs; solid conductors and coil impedances see '
         'the complex conductance. Validation warns when it changes nothing (omega eps0 eps_dc / sigma_dc < 1e-6 '
         'everywhere) and when the window is not small against the wavelength in an insulator (window diagonal > '
         'lambda / 20: full-wave regime; em_fdfd_ez / em_fdfd_3d).',
    tip='Adds the current that flows through a changing electric field (as in a capacitor) to the eddy currents.\n\n'
        'Turn it on for weakly conducting or strongly polarisable materials at high frequency, for example biological '
        'tissue, wet materials or ferrites, where the material permittivity matters. Leave it off for metals at '
        'ordinary frequencies.')
_SETTINGS = (A_TYPE_GEOMETRY_PARAM, _FREQUENCY_PARAM, DISCRETIZATION_PARAM, *AC_NONLINEAR_SETTINGS, DISPLACEMENT_PARAM,
             SUPERCONDUCTIVITY_PARAM)


# ---- material vocabulary ----
def _material_property(name, label, unit, help_text, tip):
    """AC material property Param, >= 0 (sigma_dc entries: kind, unit, bounds and flags as electric_currents')."""
    return optional_material_param(name, label, unit, MAGNETIC_PROPERTY_ARRAYS[name], 0.0, help_text, tip)


_SIGMA_DC_HELP = (
    'Sets sigma_dc_xx and _yy (component entries override it; they must be equal, else a run error); unset = 0: no '
    'induced current. Carries the eddy and solid-conductor currents; in stranded coils only the wire conductivity of '
    'the coil resistance. The electric_currents arrays: a sigma_dc(heat_T) expression reaches both. Copper 5.8e7, '
    'aluminium 3.8e7, stainless steel 1.4e6, electrical steel 2e6 (laminations: the stack value or lower), sea water '
    '4.8.')
_SIGMA_DC_TIP = ('Electrical conductivity of the material, where alternating fields induce eddy currents; empty means '
                 'an insulator.\n\nTypical: copper 5.8e7, aluminium 3.8e7, steel about 1e6 to 2e6.')
_MU_LOSS_HELP = (
    'mu = mu_dc - j mu_dc_loss (exp(+j omega t)); unset = 0. Dissipates q_magnetic = omega Im(nu) |B|^2 / 2, nu = 1 / '
    "(mu0 mu). Dispersive (tabulated mu', mu''): an expression of the swept frequency parameter. Typical: soft ferrite "
    'mu_dc 2000, mu_dc_loss 10 - 200 (rising with f); Metglas ~1e4 / 1e3 at 100 kHz.')
_EPS_DC_VALUES = ('The real permittivity at the solve frequency (a dispersive one: an expression of the swept '
                  'frequency parameter): biological tissue 1e2 - 1e4 at MHz, water 80, MnZn ferrite 1e4 - 1e5 '
                  '(dimensional resonance), coil insulation 2 - 5.')
_EPS_DC_HELP = (
    'Read only with the setting displacement_current (then j omega eps0 eps_dc joins sigma_dc in the eddy term); unset '
    '= 1 (vacuum). The electrostatics eps_dc: sets eps_dc_xx and _yy, which must be equal here (2D: the out-of-plane '
    'field). ' + _EPS_DC_VALUES)
_EPS_DC_TIP = ('Relative permittivity of the material, used only when Displacement current is on; empty means vacuum, '
               '1.\n\nTypical: water 80, ferrites 10000 or more, insulation 2 to 5.')
# public: magnetic_fields_ac_3d builds its own eps_dc Param (three arrays) with these texts
EPS_DC_HELP_VALUES, EPS_DC_TIP = _EPS_DC_VALUES, _EPS_DC_TIP
_DC_BY_NAME = {param.name: param for param in MAGNETOSTATICS_MATERIAL_PROPERTIES}
_MATERIAL_PROPERTIES = (
    *MAGNETOSTATICS_MATERIAL_PROPERTIES[:3],   # mu_dc, mu_dc_xx, mu_dc_yy (the magnetostatics Param objects)
    _DC_BY_NAME[SATURATION_ARRAY], BH_CURVE_PARAM,   # read with ac_nonlinearity 'effective_curve' (the curve Params)
    USE_LIBRARY_CURVE,
    replace(_material_property('mu_dc_loss', 'Magnetic loss (imaginary permeability)', '1', _MU_LOSS_HELP,
                               'How much magnetic energy the material turns into heat per cycle; empty means none.\n\n'
                               'Typical soft ferrites 10 to 200, rising with frequency.'),
            min=None, soft_min=0.0, soft_consequence=NEGATIVE_LOSS_CONSEQUENCE),
    _material_property('sigma_dc', 'Static conductivity', 'S/m', _SIGMA_DC_HELP, _SIGMA_DC_TIP),
    _material_property('sigma_dc_xx', 'Static conductivity along x', 'S/m',
                       'Overrides sigma_dc for this axis; must equal sigma_dc_yy.',
                       "Static conductivity along x; replaces 'Static conductivity' there."),
    _material_property('sigma_dc_yy', 'Static conductivity along y', 'S/m',
                       'Overrides sigma_dc for this axis; must equal sigma_dc_xx.',
                       "Static conductivity along y; replaces 'Static conductivity' there."),
    # kind, unit and bounds as the electrostatics eps_dc (min 1)
    static_permittivity_param('eps_dc', 'Static relative permittivity', MAGNETIC_PROPERTY_ARRAYS['eps_dc'],
                              _EPS_DC_HELP, _EPS_DC_TIP),
    LONDON_MATERIAL_PARAM,
    *CURIE_PARAMS,   # the Curie law (definition_curie; with the heat_magnetic_curie coupling)
)


# ---- feature texts ----
_CURRENT_SOURCE_DESCRIPTION = (
    'Applied current density amplitude on the selected cells, added to field J_applied_re (sources and coils add; the '
    'coupled slot current_density, field J_coupled, is separate): planar J_z, axisymmetric J_phi, signs as in '
    'magnetostatics. An impressed current: conducting material under it still carries eddy currents (use a stranded '
    'coil for a winding).')
_COIL_DESCRIPTION = (
    'Coil or conductor carrying a time-harmonic current (param conductor). Go / return pairs: two coils at +I / -I (or '
    "phase 180). Result 'table': one row [feature, " + ', '.join(COIL_RESULT_KEYS) + '] of the latest solve (also '
    'scalars <feature>_<key>): the complex current and loop voltage (stranded: R_dc I + j omega flux linkage), Z = V / '
    'I: resistance Re Z, inductance Im Z / omega, power Re(V I*) / 2; planar per m of length (A, V/m, Ohm/m, H/m, '
    'W/m), axisymmetric whole rings (A, V, Ohm, H, W). With several conductors each Z includes the mutual terms '
    '(series +I / -I: the resistances and inductances add to the loop values). Mirror planes of the model (a symmetry '
    'face): a conductor reaching a plane joins its image and reports the unfolded conductor (extra mirror_factor = 2 '
    "per plane reached): stranded in series (turns, current and J stay the drawn cross-section's; flux linkage, "
    "resistance and voltage x mirror_factor), solid in parallel (the drive is the drawn part's; current and power x "
    'mirror_factor, resistance and inductance / mirror_factor). A solid conductor reaching a plane where magnetic '
    'insulation makes A odd is a build error; a conductor off the planes has image conductors of its own, not '
    'included.')
_THIN_LAYER_DESCRIPTION = (
    'Triangle mesh only. A conducting and / or magnetic sheet (thickness d, conductivity sigma, relative_permeability '
    'mu_r) too thin to mesh, on the outlines of the selected domain objects (outline parts on the window edge are '
    'dropped) and on whole selected outer faces. Inside the sheet the field is solved exactly across its thickness '
    '(1D: gamma = (1 + j) / delta, delta = sqrt(2 / (omega mu0 mu_r sigma))): the two sides get separate potentials '
    '(doubled nodes along the sheet) coupled by nu gamma [[coth, -csch], [-csch, coth]](gamma d), so A jumps by the '
    'eddy current the sheet carries and H_t by its tangential flux; exact for every d / delta while the sheet is thin '
    'against its radius of curvature and the field scale along it. sigma = 0: a magnetic sheet carrying the '
    'tangential flux mu0 mu_r d H_t. london_depth lambda > 0 (setting superconductivity): a superconducting film, '
    'gamma^2 = 1 / lambda^2 + j omega mu0 sigma, any d / lambda; the energy column is its magnetic energy, the '
    "carriers' part joins kinetic_energy. On an outer face the sheet is one-sided with backing behind it: insulation "
    '(A = 0 behind, a conducting wall) or symmetry (H_t = 0 behind, the sheet is the half of one twice as thick on a '
    'mirror plane); the face must have no other condition. The material drawn under the line is not reduced by d. A '
    'sheet may not touch fixed_potential regions, impedance_boundary conductors, coils or a bem_exterior face; open '
    'sheet ends close on the single-valued nodes (a crack tip). Result table [feature, loss, energy] (time averages, '
    'W/m and J/m planar, W and J axisymmetric rings) and scalar <feature>_loss; the sheet loss is not in eddy_loss; '
    'magnetic_heat_induction puts it half into the elements on each side of the sheet (an outer-face sheet: the '
    'element beside it). Field plots show the window side of the doubled nodes.')
_IMPEDANCE_DESCRIPTION = (
    'Triangle mesh only. Leontovich surface impedance of a good conductor (conductivity sigma, relative_permeability '
    'mu_r) whose skin depth delta is small against its size and radius of curvature: E_t = Z_s n x H, Z_s = (1 + j) / '
    '(sigma delta). On the selected domain objects the conductor cells leave the solve (no field inside, A = 0 on '
    'their interior nodes) and their outline against the solved region carries the impedance; on selected outer faces '
    'the conductor lies beyond the window (the face must have no other condition). Time-averaged loss per area '
    '|H_t|^2 / (2 sigma delta) (a planar sheet in a uniform tangential field) and energy delta |H_t|^2 mu0 mu_r / 8; '
    'result table [feature, loss, energy] and scalar <feature>_loss (not in eddy_loss; magnetic_heat_induction puts it '
    'into the conductor elements along the outline, its skin, or on an outer face into the element beside it). The '
    'conductor may not overlap fixed_potential regions, coils or a thin_layer, nor touch a bem_exterior '
    'face, nor have a thin_gap on its outline '
    "(the gap runs with a warning with solver_defaults.model_check 'warning': no reliable force on its faces).")
_PROBE_DESCRIPTION = ('|A| (planar A_z, axisymmetric A_phi) [T m] of the cell containing the point, one sample per '
                      'solve plus one at the end of the run.')
_SLOT_DOCS = ('A/m^2', 'J_z (axisymmetric J_phi; field J_coupled), a real amplitude at phase 0 added to the '
                       'current_source and coil features; each transfer replaces it.')
_SCALARS_HELP = (
    'Totals of the model unfolded over its mirror planes (a symmetry face: x 2 per plane; coils reaching a plane join '
    'their image). energy: time-averaged magnetic energy (1/4) Re(A^H K A) of the free cells (with a bem_exterior plus '
    'the energy outside the window, planar out to return_distance; of the scattered field there beside an '
    'external_field); exterior_current_re / _im (planar with a bem_exterior): the net current [A, peak] of the model '
    'with all its images, which returns at return_distance (0 beside an insulation plane); eddy_loss: '
    'time-averaged ohmic loss, the integral of q_eddy = sigma_dc |E|^2 / 2 over the conducting cells (stranded coils '
    'excluded); magnetic_loss: (omega / 2) Im(A^H K A), the mu_dc_loss dissipation (the integral of q_magnetic only '
    'approximately at material interfaces); planar per m (J/m, W/m), axisymmetric whole rings (J, W); per enabled '
    'coil <coil>_' + ', <coil>_'.join(COIL_RESULT_KEYS) + ' as its table result; per enabled thin_layer / '
    'impedance_boundary <feature>_loss (its loss, not in eddy_loss but in the heat of magnetic_heat_induction; its '
    'energy is in energy); with displacement_current electric_energy: time-averaged (1/4) int eps0 eps_dc |E|^2 dV '
    'over the cells / elements carrying the displacement current (not in energy; eddy_loss unchanged: real eps_dc is '
    'lossless); with superconductivity kinetic_energy: the supercurrent carriers\' time-averaged energy, int mu0 '
    'lambda^2 |J_s|^2 / 4 dV with the films of thin_layer features (not in energy), and kinetic_fraction = '
    'kinetic_energy / (energy + kinetic_energy); with moving_conductor features (triangles) mechanical_power: the time '
    "average of int v . (J x B) dV over them (the field's work rate on them; eddy_loss and q_eddy hold their full "
    'sigma_dc |E + v x B|^2 / 2) and per feature <feature>_power, _loss, _force_x / _force_y / _torque_z (axisymmetric '
    '_force_z) and _axis_torque (rotation); with harmonic_losses eddy_loss (stranded windings included), magnetic_loss '
    'and the layer losses are the means over the period of all orders of the winding currents, <feature>_loss their '
    'total with the core loss and <feature>_<coil>_loss the part of each coil; energy and the coil values stay those '
    'of the fundamental; ' + CORE_LOSS_SCALARS_HELP
    + ' (W/m planar, W axisymmetric, unfolded).')
_PHYSICS_DESCRIPTION = (
    '2D quasi-static time-harmonic magnetic fields (eddy currents): curl(nu curl A) + j omega sigma_dc A = J, nu = 1 / '
    '(mu0 (mu_dc - j mu_dc_loss)), phasors exp(+j omega t) of peak amplitude; planar A_z or axisymmetric psi = r A_phi '
    'as in magnetostatics (setting geometry). B from the complex face fluxes; J_conduction = sigma_dc E, E = -j omega '
    'A (+ v of solid conductors); q_eddy, q_magnetic and w_mag are time averages. Setting displacement_current: '
    'sigma_dc + j omega eps0 eps_dc in the eddy term (J_total includes the displacement current). Setting '
    'superconductivity (triangles): materials and thin layers with a London depth carry a supercurrent (then part of '
    'J_conduction; q_eddy is the normal current only), kinetic inductance included. Outer faces default to magnetic '
    'insulation; open space beyond them: bem_exterior (triangle meshes, no air mesh) or infinite_elements (triangle '
    'meshes). No remanence (a permanent magnet is static: magnetostatics). Tensor mesh: one complex host SuperLU '
    'factorisation (scipy required); an operator change (sigma_dc(heat_T), mu_dc) first tries GMRES preconditioned '
    'with the old factor. A time-dependent study re-solves only when a material, a source or a held value changed. '
    'Iron loss of laminated cores as a post-process: feature core_loss (Steinmetz / Bertotti from the local B ellipse, '
    'field q_core). Windings of several coils: features winding, impedance_matrix (leakage, coupling, loss per '
    'conductor) and harmonic_losses (losses of a periodic current of any shape, also as the heat of a coupled heat '
    'transfer). Saturating materials (setting ac_nonlinearity): linear at mu_dc by default; effective_curve gives '
    'each one the effective permeability of its curve at the local peak |B| (fixed point; no harmonics); small_signal '
    '(triangles) linearises about the static field of a magnetostatics physics solved first in the same stationary '
    'study (differential permeability tensor). Fields are edge-extended into an EM PML ring. Triangle mesh: complex '
    'elements (setting discretization) for planar A_z or axisymmetric A_phi (not psi), same features, scalars and '
    'results; state fields per element (A at the centroid, element means of B and the densities; plots show A, B on the nodes); a solid conductor touching the '
    'axis is a run error (v / r singular). There Automatic is a double cuDSS LDL^T on the gpu backend with '
    'nvmath-python (an operator change refactorises on the kept analysis; a cuDSS refusal falls back to host SuperLU '
    'with a warning), else host SuperLU.')
_PHYSICS_SUMMARY = ('Alternating magnetic fields with eddy currents, skin and proximity effects in conductors, planar '
                    'or rotationally symmetric. Gives the field, the losses and coil resistances and inductances.')


# ---- feature callbacks ----
def _apply_coil(ctx, solver, feature_spec, values, selection):
    return solver.add_coil(feature_spec.name, ctx.domain_mask(selection.entities), current=values['current'],
                           phase=values['phase'], turns=values['turns'], conductor=values['conductor'],
                           drive=values['drive'], voltage=values['voltage'], fill_factor=values['fill_factor'],
                           winding=values['winding'], strands=values['strands'],
                           strand_diameter=values['strand_diameter'])


def _coil_result(session, solver, coil, feature_spec, options):
    """One table row [feature, COIL_RESULT_KEYS...] of the latest solve."""
    result = solver.coil_results(coil)
    units = (('A', 'A', 'V', 'V', 'Ohm', 'H', 'W') if solver.axisymmetric
             else ('A', 'A', 'V/m', 'V/m', 'Ohm/m', 'H/m', 'W/m'))
    return {'kind': 'table', 'columns': ['feature', *COIL_RESULT_KEYS], 'units': ['', *units],
            'rows': [[coil.name, *(result[key] for key in COIL_RESULT_KEYS)]], **result}


def _apply_thin_layer(ctx, solver, feature_spec, values, selection):
    """Interior sheet on the selected objects' outlines, one-sided sheet on the selected outer faces."""
    edges = ctx.boundary_edges(list(selection.objects)) if selection.objects else ()
    return solver.add_thin_layer(feature_spec.name, edges, outer_faces=tuple(selection.outer_faces),
                                 thickness=values['thickness'], sigma=values['conductivity'],
                                 mu_r=values['relative_permeability'], backing=values['backing'],
                                 london_depth=values[LONDON_ARRAY])


def _apply_impedance_boundary(ctx, solver, feature_spec, values, selection):
    """The selected objects become excluded conductors (impedance on their outline), outer faces one-sided."""
    mask = ctx.domain_mask(list(selection.objects)) if selection.objects else None
    return solver.add_impedance_boundary(feature_spec.name, conductor_mask=mask,
                                         outer_faces=tuple(selection.outer_faces), sigma=values['conductivity'],
                                         mu_r=values['relative_permeability'])


def _layer_result(session, solver, layer, feature_spec, options):
    """One table row [feature, loss, energy] of the latest solve (thin_layer / impedance_boundary)."""
    result = solver.layer_results(layer)
    units = ('W', 'J') if solver.axisymmetric else ('W/m', 'J/m')
    return {'kind': 'table', 'columns': ['feature', 'loss', 'energy'], 'units': ['', *units],
            'rows': [[layer.name, result['loss'], result['energy']]], **result}


_apply_probe, _probe_result = make_point_probe('vector potential amplitude', 'T m')


# ---- validation (CPU only) ----
def _material_issues(vctx, physics_spec, path, nonlinearity=NO_NONLINEARITY):
    """Once per model: remanence is ignored (warning per material); a saturation curve is ignored by a linear physics
    (warning); no conducting material (info). Per physics with 'effective_curve': nonlinear_material_issues."""
    issues = nonlinear_material_issues(vctx, physics_spec, nonlinearity, MAGNETIC_AC_TYPE_NAME,
                                       ('mu_dc', 'mu_dc_xx', 'mu_dc_yy'))
    if not reports_model_checks(vctx, physics_spec, MAGNETIC_AC_TYPE_NAME):
        return issues
    any_conductor = False
    for material, properties, _ in selected_material_data(vctx.spec):   # unresolved ones: reported at the material
        any_conductor = (any_conductor or conducts(properties, vctx.parameters, 'sigma_dc')
                         or sets_london_depth(properties, vctx.parameters))
        if any(evaluates_to(properties.get(name), vctx.parameters, lambda value: value != 0.0)
               for name in REMANENCE_ARRAYS):
            issues.append(Issue('warning', ('material', material.name),
                                f"material '{material.name}' sets a remanence, which magnetic_fields_ac "
                                f"'{physics_spec.name}' ignores (a permanent magnet is a static field, not a phasor "
                                'at the frequency): solve it with magnetostatics'))
        saturates = evaluates_to(properties.get(SATURATION_ARRAY), vctx.parameters, lambda value: value > 0.0)
        saturation_names = [name for name, sets in ((SATURATION_ARRAY, saturates),
                                                    (BH_CURVE_PROPERTY, properties.get(BH_CURVE_PROPERTY) is not None))
                            if sets]
        if saturation_names and nonlinearity == NO_NONLINEARITY:
            issues.append(Issue('warning', ('material', material.name),
                                f"material '{material.name}' sets {' and '.join(saturation_names)}, which "
                                f"magnetic_fields_ac '{physics_spec.name}' ignores (ac_nonlinearity 'none': linear "
                                "phasors at mu_dc; set 'effective_curve' or 'small_signal' to use the curve)"))
    if not any_conductor:
        issues.append(Issue('info', path, 'no selected material sets sigma_dc > 0: without conductors the solve is '
                                          'magnetostatics at phase 0 (no eddy currents; solid coils need sigma_dc)'))
    return issues


def _solver_issues(vctx, physics_spec, settings_values, path):
    """scipy missing (error); a cusolver_qr node (error: host matrices only); the window size (triangles: the dofs +
    circuit rows) against the host SuperLU limits (superlu_size_issues: cuDSS, MUMPS and PARDISO check their own
    estimate)."""
    if not scipy_available():
        return [Issue('error', path, 'magnetic_fields_ac assembles on the host with scipy (SuperLU or cuDSS factor), '
                                     'and scipy is not installed: pip install scipy')]
    solvers = vctx.solvers(physics_spec) or {}
    resolved = solvers.get('linear')
    if resolved is not None and resolved.values.get('back_end') == 'cusolver_qr':
        accepted = ', '.join(f"'{name}'" for name in MAGNETIC_AC_LINEAR_ROLE.setting_choices['back_end'])
        return [Issue('error', path, f"linear solver '{resolved.node}': magnetic_fields_ac factorises host matrices "
                                     f"(a host direct or cuDSS factor): use back_end {accepted}, or Automatic")]
    mesh = vctx.mesh
    if mesh is None:
        return []
    if mesh.kind == TRIANGLE_MESH:
        order = element_order(settings_values)
        dofs = int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0)
        unknowns = dofs + _circuit_rows(physics_spec)
        return superlu_size_issues(vctx, physics_spec, triangle_size_issue(unknowns, order), unknowns, path)
    sides = mesh.npml_sides
    nx, ny = mesh.nx - sides['x_lo'] - sides['x_hi'], mesh.ny - sides['y_lo'] - sides['y_hi']
    issue = size_issue('scipy_splu', nx, ny, False, False,
                       remedy='coarsen the mesh away from the conductors or shrink the domain')
    return superlu_size_issues(vctx, physics_spec, issue, nx * ny, path)


def _validate_coil(vctx, physics_spec, feature_spec, values):
    """A voltage drive needs a solid conductor; a circuit drive an external_circuit feature (triangle meshes only:
    the feature's grids)."""
    if values.get('drive') == 'voltage' and values.get('conductor') == 'stranded':
        return [Issue('warning', feature_path(physics_spec, feature_spec),
                      "drive 'voltage' applies to conductor 'solid' only: a stranded coil is driven by its current")]
    return validate_circuit_drive(vctx, physics_spec, feature_spec, values)


def saturating_material_names(vctx):
    """Names of the selected materials (library merged) with saturation_polarization > 0 or a bh_curve."""
    return [material.name for material, properties, _ in selected_material_data(vctx.spec)
            if properties.get(BH_CURVE_PROPERTY) is not None
            or evaluates_to(properties.get(SATURATION_ARRAY), vctx.parameters, lambda value: value > 0.0)]


def nonlinear_material_issues(vctx, physics_spec, nonlinearity, type_name, permeability_names):
    """'effective_curve' (both AC types; once per model of type_name and only without a magnetostatics physics of the
    same dimension, which reports them itself): the curve rules of magnetostatics (both curves in one material, a
    bh_curve the rules reject: errors), a saturation_polarization with anisotropic mu_dc (error), a bh_curve beside
    mu_dc_loss (warning: the loss tangent divides by mu_dc, unset 1)."""
    if nonlinearity != EFFECTIVE_CURVE or not reports_model_checks(vctx, physics_spec, type_name):
        return []
    static_type = MAGNETOSTATICS_TYPE_NAME if type_name == MAGNETIC_AC_TYPE_NAME else 'magnetostatics_3d'
    static_reports = any(physics.type == static_type for physics in vctx.spec.physics)
    issues = []
    saturating = []
    for material, properties, _ in selected_material_data(vctx.spec):
        if not static_reports:
            issues.extend(curve_material_issues(material, properties, vctx.parameters, (), ()))
        tabulated = properties.get(BH_CURVE_PROPERTY) is not None
        if tabulated or evaluates_to(properties.get(SATURATION_ARRAY), vctx.parameters, lambda value: value > 0.0):
            saturating.append((material, properties))
        if tabulated and properties.get('mu_dc_loss') is not None:
            issues.append(Issue('warning', ('material', material.name),
                                f"material '{material.name}' sets {BH_CURVE_PROPERTY} and mu_dc_loss: the effective "
                                'curve keeps the loss tangent mu_dc_loss / mu_dc, with mu_dc unset = 1; set mu_dc to '
                                'the initial permeability the loss was measured against'))
    if not static_reports and type_name == MAGNETIC_AC_TYPE_NAME:
        for name in anisotropic_saturation(saturating, vctx.parameters):
            issues.append(Issue('error', ('material', name),
                                f"material '{name}' sets {SATURATION_ARRAY} with mu_dc_xx != mu_dc_yy: the effective "
                                'curve is isotropic; give one mu_dc'))
    elif not static_reports:   # 3D: the three components
        for material, properties in saturating:
            components = {repr(properties.get(name, properties.get('mu_dc'))) for name in permeability_names[1:]}
            if properties.get(SATURATION_ARRAY) is not None and len(components) > 1:
                issues.append(Issue('error', ('material', material.name),
                                    f"material '{material.name}' sets {SATURATION_ARRAY} with unequal mu_dc "
                                    'components: the effective curve is isotropic; give one mu_dc'))
    return issues


def nonlinear_setting_issues(vctx, physics_spec, settings_values, bias_type):
    """ac_nonlinearity rules of both AC types: 'small_signal' needs triangles (2D) and a bias_physics of bias_type on
    the same mesh (2D: the same geometry setting) that the stationary study solves; infos when no material saturates."""
    path = ('physics', physics_spec.name)
    nonlinearity = settings_values.get('ac_nonlinearity', NO_NONLINEARITY)
    if nonlinearity == NO_NONLINEARITY:
        return []
    issues = []
    if not saturating_material_names(vctx):
        issues.append(Issue('info', path, f"ac_nonlinearity '{nonlinearity}': no selected material sets "
                                          f'{SATURATION_ARRAY} > 0 or a {BH_CURVE_PROPERTY}, so the solve is linear'))
    if nonlinearity != SMALL_SIGNAL:
        return issues
    if bias_type == MAGNETOSTATICS_TYPE_NAME and not on_triangles(vctx, physics_spec):
        issues.append(Issue('error', path, "ac_nonlinearity 'small_signal' needs a triangle mesh (the differential "
                                           'permeability is a full 2 x 2 tensor; the tensor-mesh solver holds nu_xx '
                                           "and nu_yy only): mesh with triangles or use 'effective_curve'"))
        return issues
    name = settings_values.get('bias_physics')
    if not name:
        issues.append(Issue('error', path, f"ac_nonlinearity 'small_signal' needs bias_physics: the name of a "
                                           f'{bias_type} physics on the same mesh'))
        return issues
    bias_spec = next((physics for physics in vctx.spec.physics if physics.name == name), None)
    if bias_spec is None:   # reported by the generic ref check
        return issues
    if bias_spec.type != bias_type:
        issues.append(Issue('error', path, f"bias_physics '{name}' is a {bias_spec.type} physics; it must be "
                                           f'{bias_type}'))
        return issues
    if vctx.study_type != STATIONARY_STUDY:
        issues.append(Issue('error', path, f"ac_nonlinearity 'small_signal' runs in the stationary study (it solves "
                                           f"bias_physics '{name}' first), not in a {vctx.study_type} study"))
    elif not vctx.spec.study.solves(name):
        issues.append(Issue('error', path, f"bias_physics '{name}' is not solved by the study (solved_physics leaves "
                                           'it out): add it'))
    try:
        same_mesh = vctx.spec.mesh_of(bias_spec).name == vctx.spec.mesh_of(physics_spec).name
    except KeyError:   # an unknown mesh: reported at the physics
        same_mesh = True
    if not same_mesh:
        issues.append(Issue('error', path, f"bias_physics '{name}' runs on another mesh: the small-signal solve reads "
                                           'its element fields, so both must use the same mesh'))
    if bias_type == MAGNETOSTATICS_TYPE_NAME:
        bias_values = vctx.values(vctx.registry.physics_type(bias_type).settings, bias_spec.settings)
        if bias_values and bias_values.get('geometry') != settings_values.get('geometry'):
            issues.append(Issue('error', path, f"bias_physics '{name}' uses geometry '{bias_values.get('geometry')}', "
                                               f"this physics '{settings_values.get('geometry')}': set the same"))
    return issues


def _material_number(properties, name, axis, unset, parameters):
    """Plain number of a material property component (<name>_<axis><axis>, else the isotropic <name>; axis None: the
    isotropic one only): `unset` when neither is set, None when field- / state-dependent."""
    raw = properties.get(name) if axis is None else properties.get(f'{name}_{axis}{axis}', properties.get(name))
    return unset if raw is None else plain_number(raw, parameters)


def _window_diagonal(spec, parameters, three_d):
    """Diagonal [m] of a Cartesian window (None when a size is not a plain number or the domain is not Cartesian)."""
    domain = spec.domain
    if getattr(domain, 'coordinates', 'cartesian') != 'cartesian':
        return None
    sizes = [plain_number(value, parameters)
             for value in (domain.size_x, domain.size_y, *((domain.size_z,) if three_d else ()))]
    if any(size is None for size in sizes):
        return None
    return math.sqrt(sum(size * size for size in sizes))


def displacement_issues(vctx, physics_spec, settings_values, type_name, three_d, everywhere=False) -> list:
    """Setting displacement_current on (both AC types; once per physics): displacement_limit_issues at the solve
    frequency (everywhere: magnetic_fields_ac_3d with displacement_region 'everywhere')."""
    if not settings_values.get(DISPLACEMENT_SETTING):
        return []
    frequency = plain_number(settings_values.get('frequency'), vctx.parameters)
    if frequency is None or not frequency > 0.0:
        return []
    return displacement_limit_issues(vctx, physics_spec, frequency, type_name, three_d, f'at {frequency:.4g} Hz',
                                     everywhere)


def displacement_limit_issues(vctx, physics_spec, frequency, type_name, three_d, at_text, everywhere=False) -> list:
    """The displacement_current limits at `frequency` [Hz] (> 0; at_text names it in the messages; the AC types and,
    at the fastest rate of the run, both transient types): 3D refuses eps_dc != 1 on a material with sigma_dc = 0 on
    an axis (error: insulators carry no displacement current there, em_fdfd_3d is the full-wave physics); warns when
    the window diagonal exceeds ELECTRICALLY_SMALL wavelengths in an insulator (vacuum included) and when the term
    changes nothing (omega eps0 eps_dc / sigma_dc of every conductor, 2D also (k L)^2 of the insulators, below
    NO_EFFECT_RATIO). everywhere: a 3D solve whose insulators carry the displacement current too, judged as the 2D one
    (their eps_dc is read, their waves are solved). Materials whose values depend on fields / states are skipped."""
    waves = everywhere or not three_d   # the insulators carry the displacement current
    path = ('physics', physics_spec.name)
    omega = 2.0 * math.pi * frequency
    parameters = vctx.parameters
    axes = ('x', 'y', 'z') if three_d else ('x', 'y')
    issues = []
    effect = 0.0
    known = True
    index = 1.0   # largest eps_dc mu_dc of the insulators (vacuum around everything; not waves: mu_dc only)
    for material, properties, _ in selected_material_data(vctx.spec):
        eps = _material_number(properties, 'eps_dc', None, 1.0, parameters)
        sigmas = [_material_number(properties, 'sigma_dc', axis, 0.0, parameters) for axis in axes]
        permeabilities = [_material_number(properties, 'mu_dc', axis, 1.0, parameters) for axis in axes]
        if eps is None or any(value is None for value in (*sigmas, *permeabilities)):
            known = False
            continue
        positive = [value for value in sigmas if value > 0.0]
        if positive:   # inside conductors the complex wavenumber is resolved: no wavelength rule
            effect = max(effect, omega * EPS0 * eps / min(positive))
        if len(positive) == len(sigmas):
            continue
        if not waves and eps != 1.0:
            issues.append(Issue('error', ('material', material.name),
                                f"material '{material.name}' sets eps_dc = {eps:g} but sigma_dc = 0 on an axis: "
                                f"{type_name} '{physics_spec.name}' (displacement_current on) adds the displacement "
                                'current only where sigma_dc > 0 (in insulators the vector potential is fixed only by '
                                'the gauge regularisation; there the term would make it the full-wave curl-curl): '
                                'keep eps_dc unset there, use em_fdfd_3d for a full-wave model or, in '
                                "magnetic_fields_ac_3d, set displacement_region 'everywhere'"))
        index = max(index, max(permeabilities) * (eps if waves else 1.0))
    diagonal = _window_diagonal(vctx.spec, parameters, three_d)
    if diagonal is not None:
        wavelength = C0 / (frequency * math.sqrt(index))
        if waves:
            effect = max(effect, (2.0 * math.pi * diagonal / wavelength) ** 2)
        if diagonal > ELECTRICALLY_SMALL * wavelength and everywhere:
            issues.append(Issue('warning', path,
                                f"displacement_region 'everywhere' {at_text}: the window diagonal {diagonal:.3g} m is "
                                f'{diagonal / wavelength:.2g} wavelengths in the insulators (largest eps_dc mu_dc '
                                f'{index:.4g}), more than {ELECTRICALLY_SMALL:g}. The solve is the wave equation of '
                                'the closed window: right for a shielded structure, but its outer faces reflect (box '
                                'resonances) and nothing radiates; for an open structure use em_fdfd_3d'))
        elif diagonal > ELECTRICALLY_SMALL * wavelength:
            regime = ('the 2D solve is then the wave equation inside the closed window: its outer faces reflect (box '
                      'resonances), nothing radiates' if not three_d else
                      'the insulators carry no displacement current here, so the model misses the wave there')
            issues.append(Issue('warning', path,
                                f'displacement_current {at_text}: the window diagonal {diagonal:.3g} m is '
                                f'{diagonal / wavelength:.2g} wavelengths in the insulators (lambda = c / (f sqrt('
                                f'eps_dc mu_dc)) = {wavelength:.3g} m, largest eps_dc mu_dc {index:.4g}), more than '
                                f'{ELECTRICALLY_SMALL:g}: full-wave regime, where the magnetoquasistatic model is not '
                                f'valid ({regime}); use a full-wave physics (em_fdfd_ez in 2D, em_fdfd_3d)'))
    if known and effect < NO_EFFECT_RATIO:
        where = ('omega eps0 eps_dc / sigma_dc of every conductor and (k L)^2 of the insulators' if waves else
                 'omega eps0 eps_dc / sigma_dc of every conductor (3D: only conductors carry it)')
        issues.append(Issue('warning', path,
                            f'displacement_current changes nothing visible {at_text}: {where} stay '
                            f'below {NO_EFFECT_RATIO:g} (largest {effect:.3g}); turn it off'))
    return issues


def _validate_ac(vctx, physics_spec, settings_values):
    path = ('physics', physics_spec.name)
    issues = validate_magnetic_common(vctx, physics_spec, settings_values, MAGNETIC_AC_TYPE_NAME)
    issues.extend(own_mirror_face_conflicts(vctx, physics_spec, _SURFACE_LOSS_FEATURES,
                                            feature_mirror_faces(vctx.spec, physics_spec)))
    issues.extend(displacement_issues(vctx, physics_spec, settings_values, MAGNETIC_AC_TYPE_NAME, False))
    issues.extend(london_issues(vctx, physics_spec, settings_values, MAGNETIC_AC_TYPE_NAME))
    if settings_values.get(SUPERCONDUCTIVITY_SETTING) and not on_triangles(vctx, physics_spec):
        issues.append(Issue('error', path, SUPERCONDUCTIVITY_TRIANGLES_TEXT))
    issues.extend(_solver_issues(vctx, physics_spec, settings_values, path))
    issues.extend(_material_issues(vctx, physics_spec, path, settings_values.get('ac_nonlinearity', NO_NONLINEARITY)))
    issues.extend(nonlinear_setting_issues(vctx, physics_spec, settings_values, MAGNETOSTATICS_TYPE_NAME))
    return issues


# ---- physics factory callbacks ----
SUPERCONDUCTIVITY_TRIANGLES_TEXT = ('superconductivity needs a triangle mesh (the rectangular-cell solver has no '
                                    'London term): mesh with triangles')


def _create(ctx, physics_spec, values):
    """MagneticACPhysics (tensor) or MagneticACFEMPhysics (triangles, the discretization order) with the model mirror
    faces (core.mirror.mirror_faces, this physics' signs)."""
    host_solver = ctx.solvers(physics_spec.name)['linear']
    nonlinear = nonlinear_arguments(values)
    if ctx.domain.grid_kind == TRIANGLE_MESH:
        from .solver_ac_fem import MagneticACFEMPhysics   # lazy: no solver code at definition import time
        solver = MagneticACFEMPhysics(ctx.domain, values['frequency'], axisymmetric=is_axisymmetric(values),
                                      discretization=values[DISCRETIZATION_SETTING], host_solver=host_solver,
                                      displacement=bool(values[DISPLACEMENT_SETTING]),
                                      superconductivity=bool(values[SUPERCONDUCTIVITY_SETTING]), **nonlinear)
    else:
        if values[SUPERCONDUCTIVITY_SETTING]:
            raise ValueError(f"physics '{physics_spec.name}': {SUPERCONDUCTIVITY_TRIANGLES_TEXT}")
        from .solver_ac import MagneticACPhysics   # lazy: no solver code at definition import time
        solver = MagneticACPhysics(ctx.domain, values['frequency'], axisymmetric=is_axisymmetric(values),
                                   host_solver=host_solver, displacement=bool(values[DISPLACEMENT_SETTING]),
                                   **nonlinear)
    solver.set_mirror_faces(mirror_faces(ctx.spec, physics_spec.name))   # before the coils: their image factors
    add_effective_curves(ctx, solver, values)
    if ctx.domain.grid_kind == TRIANGLE_MESH:   # periodic / sector ties and copy factor: before the coils too
        apply_periodic_conditions(ctx, physics_spec, solver)
    # a reused sweep build re-sets the frequency (both grid kinds are RerunSolvers)
    ctx.follow_parameters(physics_spec.settings, values, ('frequency',), solver.set_frequency, solver,
                          f"physics '{physics_spec.name}' frequency")
    return solver


def nonlinear_arguments(values) -> dict:
    """The solver keyword arguments of the AC_NONLINEAR_SETTINGS (both AC types)."""
    return {'nonlinearity': values['ac_nonlinearity'], 'bias_physics': values['bias_physics'] or None,
            'nonlinear_tolerance': values['nonlinear_tolerance'],
            'nonlinear_max_iterations': values['nonlinear_max_iterations'],
            'nonlinear_relaxation': values['nonlinear_relaxation']}


def add_effective_curves(ctx, solver, values) -> None:
    """'effective_curve': one add_bh_curve per material region with a bh_curve (both AC types; region.mask on the
    element meshes, the full-grid mask on tensor meshes)."""
    if values['ac_nonlinearity'] != EFFECTIVE_CURVE:
        return
    for region in ctx.material_regions:
        raw_rows = region.properties.get(BH_CURVE_PROPERTY)
        if raw_rows is not None:
            rows = resolve_values((BH_CURVE_PARAM,), {BH_CURVE_PROPERTY: raw_rows}, ctx.parameters)[BH_CURVE_PROPERTY]
            solver.add_bh_curve(region.mask, rows)


# ---- nonlinear estimates (both AC types; uncalibrated) ----
# effective_curve, per saturating element / cell (window bound): host float64 state, proposal, update, peak |B|,
# mu_dc, J_s, curve index and the Anderson history (dX, dF per depth, weighted, previous x and f)
_EFFECTIVE_ARRAYS = 7 + 3 * ANDERSON_DEPTH + 3
EFFECTIVE_ITERATIONS_GUESS = 12   # iterations of one effective_curve fixed point (a guess below the limit)


def _saturates(context) -> bool:
    return context.material_sets(SATURATION_ARRAY) or bh_curve_material_count(context.spec) > 0


def nonlinear_memory_items(settings_values, context, items, components) -> tuple:
    """Host items of ac_nonlinearity over `items` elements / cells (an upper bound: every one saturating), components
    2 (2D) or 3: effective_curve: _EFFECTIVE_ARRAYS float64 and the TABLE_POINTS inverse-fundamental tables (2 float64
    each) per bh_curve material; small_signal: the bound element indices, bias flux, tensor pairs and complex loss
    factors, plus the complex off-diagonal reluctivities over every element (the triangles' nu_xy, the tetrahedra's
    nu_cross)."""
    nonlinearity = settings_values.get('ac_nonlinearity', NO_NONLINEARITY)
    if nonlinearity == NO_NONLINEARITY or not _saturates(context):
        return ()
    if nonlinearity == EFFECTIVE_CURVE:
        return (('effective permeability loop state and Anderson history (float64, saturating elements)',
                 _EFFECTIVE_ARRAYS * FLOAT64_BYTES * items),
                ('effective-curve tables of the B-H curves (float64)',
                 2 * TABLE_POINTS * FLOAT64_BYTES * bh_curve_material_count(context.spec)))
    pairs = 3 if components == 2 else 6
    off_diagonal = 1 if components == 2 else 3
    return (('small-signal bias: elements, flux, differential tensors and loss factors (saturating elements)',
             (INT64_BYTES + (components + pairs) * FLOAT64_BYTES + COMPLEX128_BYTES) * items),
            ('off-diagonal reluctivities (complex128)', off_diagonal * COMPLEX128_BYTES * items))


def nonlinear_time_estimate(settings_values, context, unknowns, nnz, dimensions, static_solves, kind):
    """effective_curve with a saturating material: the extra iterations of each static solve (EFFECTIVE_ITERATIONS_GUESS
    - 1, at most nonlinear_max_iterations - 1), each a changed operator: counted as a factorisation and a solve of
    the 'linear' role; small_signal and linear: nothing extra (the bias physics estimates its own solve)."""
    if settings_values.get('ac_nonlinearity', NO_NONLINEARITY) != EFFECTIVE_CURVE or not _saturates(context):
        return te.TimeEstimate()
    extra = min(EFFECTIVE_ITERATIONS_GUESS, int(settings_values['nonlinear_max_iterations'])) - 1
    if extra <= 0:
        return te.TimeEstimate()
    host = {} if linear_solver_cudss(context.solvers) else {'backend': 'cpu'}
    count = float(extra) * static_solves
    scale = lu_factor_scale(context.physics_spec, context, unknowns)   # moving conductors: an LU
    host.update({'factor_scale': scale} if scale != 1.0 else {})
    return context.solver_work('linear', unknowns=unknowns, nnz=nnz, value_bytes=16, dimensions=dimensions,
                               solves=count, solves_kind='guess' if kind == 'exact' else kind, per_step=False,
                               factorizations=count, factorizations_kind='guess' if kind == 'exact' else kind,
                               factorizations_per_step=False, **host)


_N_FIELDS = len(MAGNETIC_AC_FIELD_INFOS) - 3   # fields.AC_FIELD_NAMES (the infos add mu_dc_xx / _yy, sigma_dc_xx)
_HOST_WINDOW_ARRAYS = 24   # complex128-equivalent host window arrays of one assembly / field update (estimate)
# Triangle meshes (uncalibrated): complex128 values per quadrature point of one post-processing (B (2), A, E, q_eddy,
# q_magnetic, w_mag, power and their element-integral temporaries) and host CSR copies (curl, mass, operator, eliminated
# rows / block, bordered)
_FEM_POINT_VALUES = 12
_FEM_CSR_COPIES = 6


def _cudss_items(context, n_unknowns, entries, symmetric=True) -> dict:
    """harmonic_direct.cudss_ldlt_items with this type's operator properties (symmetric False: the LU of moving
    conductors)."""
    return cudss_ldlt_items(context, n_unknowns, entries, _OPERATOR_PROPERTY_NAMES, symmetric=symmetric)


def _harmonic_method(settings_values, context, sites, rows, labels, triangles, symmetric=True) -> SolveMethod:
    """harmonic_direct.harmonic_direct_method of a magnetic_fields_ac re-solve (MagneticACPhysics on the tensor window:
    the host system built in the study; MagneticACFEMPhysics on triangles: built by finalize) with the teaching
    fields of _ac_teaching."""
    teaching = _ac_teaching(is_axisymmetric(settings_values), triangles, float(settings_values['frequency']), rows)
    return harmonic_direct_method(settings_values, context, sites, rows, labels, triangles, _OPERATOR_PROPERTY_NAMES,
                                  teaching=teaching, symmetric=symmetric)


def _ac_teaching(axisymmetric, triangles, frequency, rows) -> dict:
    """Teaching fields of the magnetic_fields_ac solve method ('method', 'assemble', 'fields'): the eddy-current
    equation of the planar A_z or of the (r, z) potential around the axis (tensor: psi = r A_phi on the planar
    operator with c = nu / r; triangles: A_phi), exp(+j omega t) peak phasors, the finite-volume cell row (tensor) and
    the losses (solver_ac: q_eddy = sigma |E|^2 / 2, q_magnetic = omega Im(nu) |B|^2 / 2)."""
    eddy = r'\mathrm{j} \omega \sigma'
    if not axisymmetric:
        governing = rf'-\nabla \cdot \left( \nu \nabla A \right) + {eddy} A &= J_{{s}} + \sigma v_{{k}}'
        unknown = ('A', 'complex amplitude of the z component of the vector potential')
        cell = (r'\sum_{f} g_{f} \left( A_{P} - A_{N} \right) + \mathrm{j} \omega \sigma_{P} V_{P} '
                r'A_{P} &= J_{P} V_{P}')
        cell_symbols = (('A_{P}', 'complex potential of cell P'),
                        ('g_{f}', 'face conductance of the reluctivity: the two half cells in series'))
        curl = r'\nabla \times \left( A \, \hat{\mathbf{z}} \right)'
    elif triangles:
        curl = r'\nabla \times \mathbf{A}'
        governing = (rf'\nabla \times \left( \nu \nabla \times \mathbf{{A}} \right) + {eddy} \mathbf{{A}} &= '
                     r'\mathbf{J}_{s} + \sigma \frac{v_{k}}{r} \hat{\varphi}')
        unknown = (r'\mathbf{A}', 'complex amplitude of the vector potential, which points around the axis')
        cell, cell_symbols = '', ()
    else:
        governing = (rf'-\nabla \cdot \left( \frac{{\nu}}{{r}} \nabla \psi \right) + \frac{{{eddy}}}{{r}} \psi &= '
                     r'J_{s} + \sigma \frac{v_{k}}{r}, \quad \psi = r A_{\varphi}')
        unknown = (r'\psi', 'complex flux function: the radius times the vector potential around the axis')
        cell = (r'\sum_{f} g_{f} \left( \psi_{P} - \psi_{N} \right) + \frac{\mathrm{j} \omega \sigma_{P}}{r_{P}} '
                r'V_{P} \psi_{P} &= J_{P} V_{P}')
        cell_symbols = ((r'\psi_{P}', 'complex flux function of cell P'),
                        ('g_{f}', 'face conductance of nu / r: the two half cells in series, each the exact '
                                  'integral of r / nu across its ring'),
                        ('r_{P}', 'radius of the centre of cell P'))
        curl = r'\nabla \times \left( A_{\varphi} \hat{\varphi} \right)'
    symbols = (unknown,
               (r'\nu', 'reluctivity, 1 / (vacuum permeability times relative permeability); complex with a magnetic '
                        'loss'),
               (r'\sigma', 'electrical conductivity'),
               (r'\omega', f'angular frequency: 2 pi times {frequency:.6g} Hz'),
               (r'\mathrm{j}', 'imaginary unit: the fields are complex amplitudes (peak values) of exp(j omega t)'),
               ('J_{s}', 'current density of the stranded coils'),
               ('v_{k}', ('loop voltage of solid conductor k per radian around the axis: its ring voltage over 2 pi '
                          if axisymmetric else 'applied voltage per length of solid conductor k ') + '(0 elsewhere)'
                         + ('; a set current makes it one more unknown' if rows else '')))
    method = dict(equation=governing + rf' \\ \mathbf{{B}} &= {curl}, \quad \delta = '
                                       r'\sqrt{\frac{2}{\omega \mu \sigma}}',
                  symbols=symbols + ((r'\mathbf{B}', 'magnetic flux density'),
                                     (r'\delta', 'skin depth: the eddy currents push the field out of a conductor, '
                                                 'which it reaches only about this deep'),
                                     (r'\mu', 'permeability')),
                  diagram=f'eddy_skin:f={frequency:.6g}')
    if triangles:   # no assemble step: finalize builds the Galerkin matrix of the Lagrange elements in the build
        direction = r'\hat{\varphi}' if axisymmetric else r'\hat{\mathbf{z}}'
        method['equation'] += (r' \\ K_{ij} &= \int \nu \left( \nabla \times \mathbf{N}_{i} \right) \cdot \left( '
                               r'\nabla \times \mathbf{N}_{j} \right) dV + \mathrm{j} \omega \int \sigma '
                               r'\mathbf{N}_{i} \cdot \mathbf{N}_{j} \, dV, \quad \mathbf{N}_{i} = N_{i} '
                               + direction)
        method['symbols'] += ((r'K_{ij}', 'the complex matrix the build assembles on the triangles (finite '
                                          'elements)'),
                              ('N_{i}', 'shape function of node i on the triangles'),
                              ('dV', 'per metre of depth' if not axisymmetric else 'around the ring: r dA times '
                                                                                    'the angle'))
    assemble = {} if not cell else dict(
        equation=cell, diagram='balance_cell:u=A,c=nu',
        symbols=cell_symbols + (('V_{P}', 'area of cell P in the drawn plane ' + (
            '(per radian around the axis)' if axisymmetric else '(times 1 m of depth)')),
                                ('J_{P}', 'coil current density in cell P')))
    applied = r'\frac{v_{k}}{r}' if axisymmetric else 'v_{k}'
    fields = dict(equation=(rf'\mathbf{{J}}_{{e}} = -{eddy} \mathbf{{A}} + \sigma {applied}, \quad p = '
                            r'\frac{\left| \mathbf{J}_{e} \right|^{2}}{2 \sigma} + \frac{\omega}{2} '
                            r'\mathrm{Im}\left( \nu \right) \left| \mathbf{B} \right|^{2}'),
                  symbols=((r'\mathbf{J}_{e}', 'eddy current density (plus the applied part in solid conductors)'),
                           ('p', 'time-averaged loss per volume, eddy currents plus magnetic loss: the heat a coupled '
                                 'heat physics receives (with the thin-layer / impedance-boundary loss in the elements '
                                 'beside their edges)')))
    return {'method': method, 'assemble': assemble, 'fields': fields}


def _triangle_memory_estimate(settings_values, mesh, context):
    """MagneticACFEMPhysics: per-element float32 fields on the run backend; host complex CSR copies, the SuperLU factor
    (counted fill; cuDSS: _cudss_estimate), nodal values, the curl quadrature cache and the point
    values of one post-processing (uncalibrated)."""
    order = element_order(settings_values)
    dofs = int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0)
    unknowns = dofs + _circuit_rows(context.physics_spec)
    elements = int(mesh.n_elements)
    points = triangle_rule(PLANAR_DEGREES[order] + int(is_axisymmetric(settings_values))).weights.size
    local = 6 if order == 2 else 3
    entries = int(round(lagrange_entries_per_dof(mesh, order) * dofs))
    moving = bool(motion_term_features(context.physics_spec))   # the motion term makes the operator an LU
    factor_items = host_ldlt_factor_items(context, 'SuperLU L + U factors (complex128, FEM counted fill)',
                                          mesh_factor_entries(mesh, order, unknowns,
                                                              periodic=closed_axes(context.physics_spec, 2)), unknowns,
                                                              entries,
                                          symmetric=not moving)
    built_items = (('host matrices (complex128 CSR copies)', _FEM_CSR_COPIES * COMPLEX128_CSR_ENTRY_BYTES * entries),
                   ('nodal A, B and loads (complex128)', 5 * COMPLEX128_BYTES * dofs),
                   ('curl quadrature cache (float64)', (2 * local + 3) * points * FLOAT64_BYTES * elements),
                   ('assembly COO (transient, complex128)', 3 * COMPLEX128_BYTES * local * local * elements))
    shown_item = ('quadrature point values of one post-processing (complex128)',
                  _FEM_POINT_VALUES * points * COMPLEX128_BYTES * elements)
    built_items += nonlinear_memory_items(settings_values, context, elements, 2)
    built_items += displacement_memory_items(settings_values, elements, 1)
    built_items += london_memory_items(settings_values, elements, 1)
    built_items += moving_memory_items(context.physics_spec, mesh, order, is_axisymmetric(settings_values), False)
    cudss = _cudss_items(context, unknowns, entries, symmetric=not moving)
    exterior = exterior_solve_text(context.physics_spec)
    method = _harmonic_method(settings_values, context, (dofs, 'mesh nodes' + (' and edges' if order == 2 else '')),
                              _circuit_rows(context.physics_spec),
                              {'assembled': [label for label, _ in built_items],
                               'factor': [label for label, _ in factor_items] + cudss.pop('factor'),
                               'solve': cudss.pop('solve'), 'fields': [shown_item[0]]}, triangles=True,
                              symmetric=not moving)
    if exterior:   # in the set-up box: finalize builds the block
        method = replace(method, set_up=method.set_up + exterior)
    return MemoryEstimate.from_items(((f'element fields ({_N_FIELDS} x float32)',
                                       _N_FIELDS * FLOAT32_BYTES * elements),),
                                     host_items=factor_items + built_items + (shown_item,), methods=(method,),
                                     **cudss)


def _memory_estimate(settings_values, mesh, context):
    """Device: the float32 phasor fields + the real window DiffusionSystem (anchor check, held cells:
    _assembly_only_system_estimate) (+ a cuDSS factor: _cudss_items); host: SuperLU factor, operator / eliminated /
    bordered matrices and window arrays; run: one window float32 transfer buffer. Triangles:
    _triangle_memory_estimate."""
    if mesh.kind == TRIANGLE_MESH:
        return _triangle_memory_estimate(settings_values, mesh, context)
    window_cells = window_cell_count(mesh)
    n_rows = _circuit_rows(context.physics_spec)
    unknowns = window_cells + n_rows   # a circuit row couples every cell of its coil: full rows of the factor
    fill = grid_fill(window_cells, linear_host_direct_at(context, unknowns)) + n_rows * unknowns
    factor_items = host_ldlt_factor_items(context, 'SuperLU L + U factors (counted)', fill, unknowns,
                                          (5 + 2 * n_rows) * window_cells)
    built_items = (('host matrices (kept stencil and eliminated; operator and rows while building, bordered per '
                    'solve; complex128)', 4 * 5 * COMPLEX128_CSR_ENTRY_BYTES * window_cells),
                   ('host window arrays (complex128)', _HOST_WINDOW_ARRAYS * COMPLEX128_BYTES * window_cells),
                   *nonlinear_memory_items(settings_values, context, window_cells, 2),
                   *displacement_memory_items(settings_values, window_cells, 1))
    transfer_item = ('field transfer buffer (window float32)', FLOAT32_BYTES * window_cells)
    cudss = _cudss_items(context, window_cells + n_rows, 5 * window_cells)
    method = _harmonic_method(settings_values, context, (window_cells, 'window cells'), n_rows,
                              {'assembled': [label for label, _ in built_items],
                               'factor': [label for label, _ in factor_items] + cudss.pop('factor'),
                               'solve': cudss.pop('solve'), 'fields': [transfer_item[0]]}, triangles=False)
    run_items = [transfer_item] + cudss.pop('run_items')
    own = MemoryEstimate.from_items(
        ((f'fields ({_N_FIELDS} x float32)', _N_FIELDS * FLOAT32_BYTES * int(mesh.n_cells)),),
        host_items=factor_items + built_items, run_items=run_items, methods=(method,), **cudss)
    return combine((own, _assembly_only_system_estimate(window_cells)))


_A_SOLVE_ITEM = 'assembled operator (A_solve)'   # the item label of core.memory_estimate.diffusion_system_estimate


def _assembly_only_system_estimate(window_cells) -> MemoryEstimate:
    """The real float64 window DiffusionSystem of MagneticACPhysics (mu_dc / anchor check, held cells): no CG workspace
    or Jacobi diagonal (pcg=False: _AssemblyOnlySolver ignores the preconditioner), and its A_solve values a build
    transient (dropped after the checks: MagneticACPhysics._assemble). The linear-model nu / mu_dc window values are
    temporaries of the assembly (MagneticPhysics keeps them only while saturating, which this type never does)."""
    # caller_arrays: c_xx, c_yy = nu / r of the inherited MagneticPhysics._assemble, held through the assembly
    system = diffusion_system_estimate(window_cells, 'float64', pcg=False, caller_arrays=2)
    operator = [size for label, size in system.items if label == _A_SOLVE_ITEM]
    if len(operator) != 1:
        raise RuntimeError(f"magnetic_fields_ac estimate: diffusion_system_estimate has no single '{_A_SOLVE_ITEM}' "
                           'item (renamed?): the dropped A_solve cannot be moved to the build transient')
    return MemoryEstimate.from_items(
        tuple(item for item in system.items if item[0] != _A_SOLVE_ITEM), build_extra=system.build_extra + operator[0],
        host_items=system.host_items, run_items=system.run_items, transient_items=system.transient_items)


# run-time estimate guess: GMRES iterations of one recycled-factor solve after an operator change (sigma_dc / mu_dc
# following a state field; calibrate from the 'linear' role counters gmres_iterations / recycled_solves)
RECYCLED_GMRES_ITERATIONS_GUESS = 8
_OPERATOR_PROPERTY_NAMES = tuple(param.name for param in _MATERIAL_PROPERTIES)
# public names of the Params the other harmonic types share (same Param objects across types)
MAGNETIC_AC_MATERIAL_PROPERTIES = _MATERIAL_PROPERTIES
FREQUENCY_PARAM = _FREQUENCY_PARAM


def _circuit_rows(physics_spec) -> int:
    """Bordered rows: enabled solid coils driven by a current or an external circuit (raw params, defaults filled; the
    circuit's own MNA rows are a small dense system, not counted)."""
    return sum(1 for feature in physics_spec.features
               if feature.enabled and feature.type == 'coil' and isinstance(feature.params, dict)
               and feature.params.get('conductor', 'stranded') == 'solid'
               and feature.params.get('drive', 'current') in ('current', CIRCUIT_DRIVE))


def _time_estimate(settings_values, mesh, context):
    """Complex factor of the window system (+ one bordered row per current-driven solid conductor) through the 'linear'
    role (host SuperLU or cuDSS) after the real window assembly and the host build; re-solves reuse the factor, an
    operator following a state is rebuilt and solved by recycled-factor GMRES (cuDSS: refactorised on its plan); per
    step of a time_dependent study when driven. Triangles: the 'linear' work on the FEM unknowns only."""
    rows = _circuit_rows(context.physics_spec)
    ports = circuit_port_count(context.physics_spec)
    rebuilds = material_follows_state(context, _OPERATOR_PROPERTY_NAMES)
    driven = coupling_target(context) or rebuilds
    per_step = context.time_dependent and driven
    if per_step:   # at most one re-solve per step (only after an input changed); the first solve is step 1's
        later, kind = 1.0, 'bounded'
    else:
        solves, kind, _ = context.static_solves() if driven else (1.0, 'exact', None)
        later = solves - 1.0

    # a cuDSS factor is not recyclable: each operator rebuild refactorises on its plan (and solves) instead of GMRES
    on_cudss = linear_solver_cudss(context.solvers)
    refactorised = on_cudss and rebuilds

    def linear_work(unknowns, nnz):
        if refactorised:
            counts = dict(solves=later if per_step else 1.0 + later, solves_kind=kind, per_step=per_step,
                          factorizations=later if per_step else 1.0 + later, factorizations_kind=kind,
                          factorizations_per_step=per_step)
        else:
            counts = dict(solves=1.0 if per_step or rebuilds else 1.0 + later,
                          solves_kind='exact' if rebuilds else kind, per_step=per_step and not rebuilds,
                          factorizations=1.0, factorizations_per_step=False)
        host = {} if on_cudss else {'backend': 'cpu'}   # SuperLU: factorize_host on either backend
        counts['solves'] += ports * counts['factorizations']   # FieldCircuit: one solve per port column and operator
        scale = lu_factor_scale(context.physics_spec, context, unknowns)   # moving conductors: an LU
        return context.solver_work('linear', unknowns=unknowns, nnz=nnz, value_bytes=16, dimensions=2, **counts,
                                   **host, **({'factor_scale': scale} if scale != 1.0 else {}))

    static = (1.0, 'bounded') if per_step else (1.0 + later, kind)
    if mesh.kind == TRIANGLE_MESH:
        order = element_order(settings_values)
        dofs = float(int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0))
        entries = lagrange_entries_per_dof(mesh, order) * dofs
        elements = float(mesh.n_elements)
        points = triangle_rule(PLANAR_DEGREES[order] + int(is_axisymmetric(settings_values))).weights.size
        local = 6 if order == 2 else 3
        element_bytes = (_FEM_UPDATE_BYTES_PER_POINT * points + _FEM_RECOVERY_BYTES_PER_NODE * local
                         + _FEM_RESULT_BYTES_PER_ELEMENT)
        update_ops = (te.HostStream(element_bytes * elements + _FEM_UPDATE_BYTES_PER_DOF * dofs
                                    + _FEM_BORDER_COPIES * COMPLEX128_CSR_ENTRY_BYTES * entries),
                      te.Transfer(_N_FIELDS * FLOAT32_BYTES * elements), numpy_calls(_FEM_UPDATE_NUMPY_CALLS))
        update = te.TimeItem(FIELD_UPDATE_ITEM, 'solve', 1.0 if per_step else 1.0 + later, kind, update_ops,
                             per_step=per_step, counter=('solvers', context.name, 'counters', 'solves'))
        nonlinear = nonlinear_time_estimate(settings_values, context, dofs + rows, entries, 2, *static)
        # the first operator is the build's (_build_time_estimate)
        skipped = ('triangle operator rebuilds' + ('' if on_cudss else ' and recycled-factor GMRES'),) if rebuilds else ()
        if nonlinear.items:
            skipped += ('triangle operator rebuilds of the effective permeability iterations',)
        skipped += lu_not_estimated(context.physics_spec, context)
        # moving conductors: the motion blocks once (rebuilt with every operator rebuild: not counted) and their
        # totals per field update
        motion = moving_time_items(context.physics_spec, mesh, order, is_axisymmetric(settings_values), False,
                                   count=1.0 if per_step else 1.0 + later, count_kind=kind, per_step=per_step)
        harmonics = harmonic_time_estimate(context.physics_spec, mesh, context, dofs + rows, entries, static[0])
        return te.combine((te.TimeEstimate((update, *motion), not_estimated=skipped),
                           linear_work(dofs + rows, entries), nonlinear, harmonics))
    cells = float(context.window_cells())
    unknowns = cells + rows
    nnz = 5.0 * cells
    # real window DiffusionSystem (anchor check, held cells); host complex operator, eliminated and sliced copies
    build_ops = (te.Elementwise(6 * FLOAT64_BYTES * nnz, 2 * FLOAT64_BYTES * nnz, launches=30), te.PythonCalls(60),
                 te.HostStream(2 * 3 * COMPLEX128_CSR_ENTRY_BYTES * nnz), te.PythonCalls(100))
    # source and bordered system, the host phasor field arrays, one float32 transfer per field
    update_ops = (te.HostStream(2 * _HOST_WINDOW_ARRAYS * COMPLEX128_BYTES * cells
                                + 2 * COMPLEX128_CSR_ENTRY_BYTES * nnz),
                  te.Transfer(_N_FIELDS * FLOAT32_BYTES * cells), te.PythonCalls(80))
    items = [te.TimeItem(HOST_BUILD_ITEM, 'build', 1.0, 'exact', build_ops)]
    items.append(te.TimeItem(FIELD_UPDATE_ITEM, 'solve', 1.0 if per_step else 1.0 + later, kind, update_ops,
                             per_step=per_step, counter=('solvers', context.name, 'counters', 'solves')))
    linear = linear_work(unknowns, nnz)
    if rebuilds and later > 0 and on_cudss:
        items.append(te.TimeItem(REBUILD_ITEM, 'build', later, kind, build_ops, per_step=per_step))
    elif rebuilds and later > 0:
        gmres_ops = (te.HostSolve(unknowns, 2, True),
                     te.HostStream(COMPLEX128_CSR_ENTRY_BYTES * nnz + 4 * COMPLEX128_BYTES * unknowns),
                     # complex Gram-Schmidt against half the Krylov basis on average
                     te.DenseFlops(8.0 * unknowns * 0.5 * RECYCLED_GMRES_ITERATIONS_GUESS, host=True))
        items += [te.TimeItem(REBUILD_ITEM, 'build', later, kind, build_ops, per_step=per_step),
                  te.TimeItem(RECYCLED_ITEM, 'iteration', later * RECYCLED_GMRES_ITERATIONS_GUESS,
                              'guess', gmres_ops, limit=later * RECYCLE_MAX_ITERATIONS, per_step=per_step,
                              counter=('solvers', context.name, 'roles', 'linear', 'counters', 'gmres_iterations'))]
    nonlinear = nonlinear_time_estimate(settings_values, context, unknowns, nnz, 2, *static)
    if nonlinear.items:   # each extra iteration also rebuilds the host system
        extra = static[0] * (min(EFFECTIVE_ITERATIONS_GUESS, int(settings_values['nonlinear_max_iterations'])) - 1)
        items.append(te.TimeItem(REBUILD_ITEM + ' (effective permeability iterations)', 'build', extra, 'guess',
                                 build_ops))
    harmonics = harmonic_time_estimate(context.physics_spec, mesh, context, unknowns, nnz, static[0])
    return te.combine((te.TimeEstimate(tuple(items)), linear, nonlinear, harmonics))


# Host bytes (read + written) of one triangle re-solve, counted from MagneticACFEMPhysics._solve / _publish. Per rule
# point: flux and potential (the operator and the gathered dofs, ~440), E (~140), the four densities (~480), the six
# element integrals (~150) and the source load (~80)
_FEM_UPDATE_BYTES_PER_POINT = 1300
# per local node of nodal_flux_density: geometry (340), gradients and curl operator (1000), B (320), the nodal mean (190)
_FEM_RECOVERY_BYTES_PER_NODE = 1850
_FEM_RESULT_BYTES_PER_ELEMENT = 3000   # centroid values, means, currents, amplitudes and the float32 casts
_FEM_UPDATE_BYTES_PER_DOF = 400        # right-hand side, solution scatters, three ring-extended full-mesh arrays
_FEM_BORDER_COPIES = 4                 # CSR passes of bordered_system (copy, border, conversion to the solver's layout)
_FEM_UPDATE_NUMPY_CALLS = 250


def _build_time_estimate(settings_values, mesh, context, shapes):
    """Triangles: the dof maps of the full mesh and the window and the first operator of finalize (complex curl, real
    eddy mass, complex with displacement_current), a bem_exterior's block; the tensor window builds its operator in the
    study (_time_estimate)."""
    if mesh.kind != TRIANGLE_MESH:
        return te.TimeEstimate()
    order = element_order(settings_values)
    axisymmetric = is_axisymmetric(settings_values)
    dofs = float(int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0))
    elements = float(mesh.n_elements)
    term = dict(elements=elements, dofs=dofs, order=order, degree=PLANAR_DEGREES[order] + int(axisymmetric), pml=False,
                axisymmetric=axisymmetric)
    maps = 2.0 * dof_map_bytes(elements * (6 if order == 2 else 3), order)
    window = te.TimeEstimate((
        te.TimeItem('triangle dof maps', 'build', 1.0, 'exact', (te.HostStream(maps), numpy_calls(30))),
        te.TimeItem('curl matrix assembly', 'build', 1.0, 'exact',
                    element_term_ops(kind='stiffness', value_bytes=COMPLEX128_BYTES, **term)),
        te.TimeItem('eddy-current mass assembly', 'build', 1.0, 'exact',   # complex admittivity: displacement current
                    element_term_ops(kind='mass', value_bytes=(COMPLEX128_BYTES if any(
                        settings_values.get(name) for name in (DISPLACEMENT_SETTING, SUPERCONDUCTIVITY_SETTING))
                        else FLOAT64_BYTES), **term))))
    return te.combine((window, exterior_build_time(settings_values, mesh, context, shapes, complex_operator=True)))


def displacement_scalar_names(settings_values) -> tuple:
    """('electric_energy',) with the setting displacement_current on (both AC types), else ()."""
    return ('electric_energy',) if settings_values.get(DISPLACEMENT_SETTING) else ()


def displacement_memory_items(settings_values, items, components) -> tuple:
    """Host items of displacement_current (both AC types): eps0 eps_dc (float64) and the complex admittivity
    (complex128) of `components` per item, held beside the eddy conductivity; () when off."""
    if not settings_values.get(DISPLACEMENT_SETTING):
        return ()
    return (('displacement current: permittivity and complex admittivity (host float64 / complex128)',
             components * (FLOAT64_BYTES + COMPLEX128_BYTES) * int(items)),)


def _scalar_outputs(settings_values, physics_spec):
    """energy, eddy_loss, magnetic_loss (electric_energy with displacement_current, exterior_current_re / _im with a
    planar bem_exterior; KINETIC_SCALARS with superconductivity), then <coil>_<key> per enabled coil, <feature>_loss
    per enabled thin_layer / impedance_boundary feature, <feature>_loss per core_loss."""
    names = ['energy', 'eddy_loss', 'magnetic_loss', *displacement_scalar_names(settings_values),
             *kinetic_scalar_names(settings_values)]
    if enabled_exterior(physics_spec) and not is_axisymmetric(settings_values):
        names += ['exterior_current_re', 'exterior_current_im']
    for feature in physics_spec.features:
        if feature.enabled and feature.type == 'coil':
            names.extend(f'{feature.name}_{key}' for key in COIL_RESULT_KEYS)
        elif feature.enabled and feature.type in _SURFACE_LOSS_FEATURES:
            names.append(f'{feature.name}_loss')
    return tuple(names + core_loss_scalar_names(physics_spec)
                 + moving_scalar_names(physics_spec, is_axisymmetric(settings_values))
                 + list(harmonic_loss_scalar_names(physics_spec)))


# ---- type ----
_DC_FEATURES_BY_NAME = {feature.name: feature for feature in MAGNETOSTATICS_FEATURES}
MAGNETIC_AC_FEATURES = (
    # the magnetostatics features, but its infinite_elements (also rectangular cells) as the triangles-only copy: the
    # tensor AC operator (ac_operator) does not read the stretched geometry (MagneticACPhysics.set_infinite_elements)
    *(INFINITE_ELEMENTS_2D_TRIANGLES if name == INFINITE_ELEMENTS_FEATURE else _DC_FEATURES_BY_NAME[name]
      for name in _SHARED_FEATURE_NAMES),
    BEM_EXTERIOR_AC_2D,   # its own copy: planar closed at return_distance
    _DC_FEATURES_BY_NAME[PERIODIC_FEATURE],
    FeatureType('current_source', 'Current density', 'domain_condition', 'domain',
                params=(Param('density', 'float', 1e6, label='Current density amplitude', unit='A/m^2',
                              field_dependent=True,
                              help='Phase 0.',
                              tip='Amplitude of the alternating current per area flowing out of the drawing (in '
                                  'axisymmetric models: around the axis).'),),
                summary='Drives a given alternating current per area through the selected domains.',
                description=_CURRENT_SOURCE_DESCRIPTION, apply=apply_current_source, grids=BOTH_2D_GRIDS),
    FeatureType('coil', 'Coil or conductor', 'domain_condition', 'domain', result_kind='table',
                params=(Param('conductor', 'choice', 'stranded', label='Conductor', choices=CONDUCTORS,
                              choice_labels=(('stranded', 'Stranded winding'), ('solid', 'Solid conductor')),
                              help="'stranded': many thin turns, uniform J = turns I / area, no eddy currents (the "
                                   "cells' sigma_dc only sets the coil resistance); 'solid': one massive conductor "
                                   '(cells need sigma_dc or london_depth > 0), J = sigma_dc (v - j omega A) / r with '
                                   'the applied field v uniform over it, skin and proximity effects included.',
                              tip='- Stranded winding: many thin turns, the current is spread evenly.\n'
                                  '- Solid conductor: one massive bar or ring; the current redistributes by the skin '
                                  'and proximity effects.'),
                        Param('drive', 'choice', 'current', label='Drive', choices=(*DRIVES, CIRCUIT_DRIVE),
                              choice_labels=(('current', 'Current'), ('voltage', 'Voltage'),
                                             (CIRCUIT_DRIVE, 'External circuit')),
                              help="'current': one circuit row, the solve finds v; 'voltage' (solid only): the solve "
                                   "finds the current; 'circuit' (triangle meshes, stranded or solid): an "
                                   'external_circuit feature of this physics names the coil in an X line and solves '
                                   'its current with the field (current, voltage and phase are then ignored). Stranded '
                                   'coils are otherwise current-driven.',
                              tip='Whether the current or the voltage of the conductor is given, or an external '
                                  'circuit drives it.'),
                        Param('current', 'float', 1.0, label='Current amplitude', unit='A',
                              visible_if=(('conductor', ('stranded',)), ('drive', ('current',))),
                              help='Peak, per turn (solid: total; a conductor reaching a mirror plane reports '
                                   'mirror_factor times it), > 0 along +z (axisymmetric: counter-clockwise seen from '
                                   '+z).',
                              tip='Peak value of the alternating current; the sign sets the direction.'),
                        Param('voltage', 'float', 1e-3, label='Voltage amplitude', unit='V/m',
                              space_units=(('axisymmetric', 'V'),), visible_if=(('drive', ('voltage',)),),
                              help='Peak loop voltage: planar v (per m of length), axisymmetric around the ring '
                                   '(v = voltage / (2 pi r)).',
                              tip='Peak voltage driving the conductor (planar models: per metre of length).'),
                        Param('phase', 'float', 0.0, label='Phase', unit='deg',
                              help='Of the current or voltage phasor; held potentials and the external field are at '
                                   'phase 0.',
                              tip='Phase shift of this current in degrees; 180 reverses it.'),
                        Param('turns', 'int', 1, label='Turns', unit='1', min=1,
                              visible_if=(('conductor', ('stranded',)),),
                              help='Spread over the selected cross-section.',
                              tip='Number of wire turns in the selected cross-section.'),
                        Param('fill_factor', 'float', 1.0, label='Copper fill factor', unit='1', min=0.0,
                              max=1.0, min_exclusive=True, visible_if=(('conductor', ('stranded',)),),
                              help='Conducting share of the cross-section; coil resistance = '
                                   'turns^2 / (fill_factor area^2) times the sum of (path length / sigma_dc) area '
                                   'over its cells (0 where sigma_dc is unset: an ideal winding).',
                              tip='Share of the winding cross-section that is wire; sets the coil resistance.'),
                        *litz_coil_params()),
                summary='A winding of thin turns or a solid conductor carrying an alternating current; reports its '
                        'current, voltage, resistance, inductance and loss.',
                description=_COIL_DESCRIPTION, apply=_apply_coil, result=_coil_result, validate=_validate_coil,
                grids=BOTH_2D_GRIDS),
    FeatureType('thin_layer', 'Thin conducting layer', 'boundary_condition', 'boundary', result_kind='table',
                params=(Param('thickness', 'float', 1e-4, label='Layer thickness', unit='m', min=0.0,
                              min_exclusive=True,
                              help='Sheet thickness d; any d / delta, small against the curvature radius.',
                              tip='Thickness of the sheet; it is not meshed.'),
                        Param('conductivity', 'float', 5.8e7, label='Conductivity', unit='S/m', min=0.0,
                              help='sigma of the sheet; 0: a purely magnetic sheet.',
                              tip='Electrical conductivity of the sheet; 0 for a magnetic foil that carries no '
                                  'current.\n\nCopper 5.8e7, aluminium 3.8e7, steel about 1e6.'),
                        LAYER_LONDON_PARAM,
                        Param('relative_permeability', 'float', 1.0, label='Relative permeability', unit='1',
                              min=0.0, min_exclusive=True,
                              help='mu_r of the sheet (real).',
                              tip='Relative permeability of the sheet; 1 for copper or aluminium.'),
                        Param('backing', 'choice', 'insulation', label='Behind an outer face',
                              choices=('insulation', 'symmetry'),
                              choice_labels=(('insulation', 'Magnetic insulation'), ('symmetry', 'Symmetry plane')),
                              help="Selected outer faces only: 'insulation' A = 0 behind the sheet, 'symmetry' H_t = "
                                   '0 behind it (the mirror plane through a sheet of thickness 2 d).',
                              tip='What lies behind a sheet on an outer face of the domain.')),
                summary='A metal sheet or foil too thin to mesh on domain outlines or outer faces: shields alternating '
                        'fields with its eddy currents and reports its loss.',
                description=_THIN_LAYER_DESCRIPTION, apply=_apply_thin_layer, result=_layer_result,
                grids=(TRIANGLE_MESH,)),
    FeatureType('impedance_boundary', 'Impedance boundary', 'boundary_condition', 'boundary', result_kind='table',
                params=(Param('conductivity', 'float', 5.8e7, label='Conductivity', unit='S/m', min=0.0,
                              min_exclusive=True,
                              help='sigma of the conductor.',
                              tip='Electrical conductivity of the conductor.\n\nCopper 5.8e7, aluminium 3.8e7.'),
                        Param('relative_permeability', 'float', 1.0, label='Relative permeability', unit='1',
                              min=0.0, min_exclusive=True,
                              help='mu_r of the conductor (real).',
                              tip='Relative permeability of the conductor; 1 for copper or aluminium.')),
                summary='Replaces a good conductor by its surface: the field stays out of it apart from a thin skin '
                        'layer, whose loss is reported. Saves meshing the skin depth.',
                description=_IMPEDANCE_DESCRIPTION, apply=_apply_impedance_boundary, result=_layer_result,
                grids=(TRIANGLE_MESH,)),
    FeatureType('probe', 'Vector potential probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                result_kind='timeseries',
                summary='Records the amplitude of the magnetic vector potential at a point after every solve.',
                description=_PROBE_DESCRIPTION, apply=_apply_probe, result=_probe_result,
                validate=validate_points_inside, grids=BOTH_2D_GRIDS),
    # MagneticACFEMPhysics only (its circuit_ports)
    external_circuit_feature(('coil',), (TRIANGLE_MESH,), analyses=('harmonic',)),
    core_loss_feature(BOTH_2D_GRIDS, False, lambda solver: 'W' if solver.axisymmetric else 'W/m',
                      'time averages; planar per m of length in W/m, axisymmetric whole rings in W; unfolded over the '
                      'model mirror planes'),
    laminated_core_feature(BOTH_2D_GRIDS),
    impedance_matrix_feature(BOTH_2D_GRIDS, True),
    magnetic_force_feature(2, BOTH_2D_GRIDS, ac=True),
    moving_conductor_feature_2d(False),
    winding_feature(BOTH_2D_GRIDS, True),
    harmonic_losses_feature(BOTH_2D_GRIDS),
)

_FIELD_INFOS = tuple(MAGNETIC_AC_FIELD_INFOS.values())


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    """GUI text of the discretisation on mesh_kind (no extra problems: validation and the run cover the rest)."""
    if mesh_kind == TRIANGLE_MESH:
        order = 'quadratic' if element_order(settings_values) == 2 else 'linear'
        return (f'Finite elements on triangles ({order} elements) for the complex vector potential, solved directly '
                '(no iteration) once per frequency. Every feature works here; a solid conductor must not touch the '
                'symmetry axis.', [])
    return 'Finite volumes on rectangular cells, solved directly (no iteration) once per frequency.', []

MAGNETIC_FIELDS_AC = PhysicsType(
    name=MAGNETIC_AC_TYPE_NAME,
    label='Magnetic Fields, AC (2D)',
    default_instance_name='magnetic',
    family='',
    group='electrical',
    spaces_2d=('planar', 'axisymmetric'),
    space_settings=AXISYMMETRIC_SPACE_SETTINGS,
    description=_PHYSICS_DESCRIPTION,
    summary=_PHYSICS_SUMMARY,
    settings=_SETTINGS,
    features=MAGNETIC_AC_FEATURES,
    material_properties=_MATERIAL_PROPERTIES,
    unset_values=AC_UNSET_VALUES,
    ignored_material_properties=dict(IGNORED_MAGNET_LAW_NO_REMANENCE),
    material_schema=dict(MAGNETIC_AC_SCHEMA),
    optional_material_schema={**OPTIONAL_MAGNETIC_AC_SCHEMA,
                              SATURATION_ARRAY: OPTIONAL_MAGNETIC_SCHEMA[SATURATION_ARRAY]},
    state_fields=_FIELD_INFOS,
    output_fields=_FIELD_INFOS,
    source_slots={'current_density': _SLOT_DOCS},
    supported_studies=(STATIONARY_STUDY, TIME_DEPENDENT_STUDY),
    default_study={'type': STATIONARY_STUDY},
    uses_dispersion=False,
    create=_create,
    validate=_validate_ac,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    build_time_estimate=_build_time_estimate,
    scalar_outputs=with_force_scalars(_scalar_outputs, 2),
    scalar_outputs_help=_SCALARS_HELP + force_scalars_help(2, ' Time averages.'),
    dimensions=(2,),
    solver_roles={'linear': MAGNETIC_AC_LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # host-assembled complex system; fields and the real window system on the Domain's xp
    grids=(TENSOR_MESH, TRIANGLE_MESH),   # triangles: MagneticACFEMPhysics (solver_ac_fem.py)
    mesh_method=_mesh_method,
    mesh_periodic_axes=periodic_mesh_axes,
)


def _selftest_cases():
    """The magnetic_fields_ac SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests_ac import AC_SELFTEST_CASES
    from .selftests_ac_fem import AC_FEM_SELFTEST_CASES
    from .selftests_ac_nonlinear import AC_NONLINEAR_CASES
    from .selftests_backend import AC_BACKEND_SELFTEST_CASES
    from .selftests_body_force import BODY_FORCE_AC_SELFTEST_CASES
    from .selftests_core_loss import CORE_LOSS_AC_CASES
    from .selftests_homogenization import HOMOGENIZATION_SELFTEST_CASES
    from .selftests_infinite import INFINITE_AC_CASES
    from .selftests_thin_layers import THIN_LAYER_AC_CASES
    return (AC_SELFTEST_CASES + AC_BACKEND_SELFTEST_CASES + AC_FEM_SELFTEST_CASES + CORE_LOSS_AC_CASES
            + AC_NONLINEAR_CASES + INFINITE_AC_CASES + THIN_LAYER_AC_CASES + HOMOGENIZATION_SELFTEST_CASES
            + BODY_FORCE_AC_SELFTEST_CASES)


def register(registry):
    """The magnetic_fields_ac type, the 'busbar_proximity' and 'flux_concentrator_needle_ac' templates, then the
    selftest loader."""
    registry.register_physics(MAGNETIC_FIELDS_AC)
    registry.register_template(
        'busbar_proximity', BUSBAR_LABEL, BUSBAR_DESCRIPTION, busbar_proximity_spec,
        summary='Two copper bars carrying opposite alternating currents: the current crowds onto the facing sides, '
                'raising the resistance with frequency. Planar, frequency sweep.')
    registry.register_template(
        'flux_concentrator_needle_ac', NEEDLE_AC_LABEL, NEEDLE_AC_DESCRIPTION, flux_concentrator_needle_ac_spec,
        summary='The flux-concentrator needle in an alternating field: eddy currents in the needle reduce the gain '
                'below its tip as the frequency rises. Axisymmetric, frequency sweep.')
    registry.register_selftests(_selftest_cases)
