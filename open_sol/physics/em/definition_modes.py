"""Model definition of 'em_modes' (full-vector cross-section modes: settings, material vocabulary, mode table /
dispersion features) on definition_common, with its templates and self-tests; definition.register calls register."""
import math

from ...core import time_estimate as te
from ...core.constants import FACES, TENSOR_MESH, TRIANGLE_MESH
from ...core.memory_estimate import COMPLEX128_BYTES, FLOAT64_BYTES, MemoryEstimate
from ...core.mirror import MIRROR_SIGNS
from ...core.model_check import reported_elsewhere
from ...model.definition_helpers import eigen_factorization, eigen_role, selected_material_sets, superlu_size_issues
from ...model.schema import (MODE_ANALYSIS_STUDY, THERMAL_NOISE_STUDY, FeatureType, Issue, Param, PhysicsType,
                             SolverRole, feature_path, refusal_issue, resolve_values)
from ...solvers.arpack_shift_invert import CUDSS_FACTORIZATIONS, MIXED_FACTORIZATIONS
from ...solvers.line_block import factor_solve_ops
from .definition_common import (BOTH_GRIDS, CPML_BC_HELP, DEFAULT_WAVELENGTH, EM_FAMILY, FREQUENCY_DOMAIN_STUDY,
                                HOST_DIRECT_NAMES, OPTOMECHANICAL_STUDIES, PERIODIC_BC_HELP, all_solved_wavelengths,
                                apply_pec,
                                boundary_settings_params, eigen_backend_kwargs, em_material_params, em_unset_values,
                                fem_size_issues,
                                first_solved_wavelength, kept_line_block_factors, make_validate_physics, mesh_kind,
                                object_result, other_em_physics_labels, physics_counter, raw_settings,
                                resolved_solved_wavelengths, role_counter,
                                scipy_issues, source_slot_docs, unused_wavelength_issues,
                                write_dispersive_materials)
from .cross_section_modes import (BEND_MODELS, GROUP_TARGETED_APPLICATIONS, LINE_BLOCK_BOTH_PERIODIC_TEXT,
                                  cpml_cross_section, group_targeted, judged_mode_search, line_block_axis,
                                  mode_default_basis, mode_eigen_count, pml_basis, size_issue_for)
from .definition_bloch import bloch_active_axes, bloch_params, fdfd_bloch_issues, fdfd_domain_requirements
from .definition_quantum_em import cavity_drive_feature, modes_loss_budget_feature, quantum_readout_feature
from .device_templates import DEVICE_TEMPLATES
from .fibre_coupling import (FIBRE_MODES, FIBRE_POLARIZATIONS, LP11_CUTOFF_V, fibre_coupling_bytes,
                             fibre_coupling_result, gaussian_fibre, step_index_fibre)
from .index_sensitivity import index_sensitivity_result
from .library_nonlinear import library_d_tensor, library_issues
from .fem_modes import (DISCRETIZATION_ORDERS, FEM_ENTRIES_PER_ROW, FEM_LU_FILL_FACTOR, PERIODIC_TEXT,
                        estimated_transverse_unknowns, estimated_unknowns, fem_mode_bytes, sample_basis_bytes)
from .materials import EM_MATERIAL_SCHEMAS, GYRATION_ARRAYS
from .memory_estimates import (cross_section_row_entries, fem_modes_polished, modes_memory_estimate,
                               pec_memory_estimate)
from .mode_dispersion import (DEFAULT_DISPERSION_STEP, DISPERSION_STEP_CONSEQUENCE, DISPERSION_STEP_LIMITS,
                              DISPERSION_STEP_MULTIPLES, DISPERSION_STEP_SOFT_LIMITS, ring_dispersion_result)
from .mode_methods import DETACHED_FACTORISATIONS_ITEM, FEM_MODE_ASSEMBLY_ITEM, MODE_ASSEMBLY_ITEM
from .mode_follow import OTHER_MODE, SAME_MODE
from .definition_mode_shift import INDEX_SHIFT, SOLVED_ONCE_STUDIES, solved_once_issues
from .nonlinear_overlap import (RING_CRYSTALS, VOIGT_NAMES, parity_tensors, shg_overlap_result, turning_share,
                                voigt_tensor)
from .renderer import ModeRenderer
from .roughness_loss import (AUTOCORRELATIONS, BEND_CONSEQUENCE, BEND_MESSAGE, WALL_SETS, roughness_loss_bytes,
                             roughness_loss_result)
from .selftests_carriers import (PN_ELECTROSTATICS_DESCRIPTION, PN_ELECTROSTATICS_LABEL, PN_PRESCRIBED_DESCRIPTION,
                                 PN_PRESCRIBED_LABEL, pn_phase_shifter_depletion_spec,
                                 pn_phase_shifter_electrostatics_spec)
from .selftests_em_modes import (STRIP_WAVEGUIDE_MODES_DESCRIPTION, STRIP_WAVEGUIDE_MODES_LABEL,
                                 THERMO_OPTIC_PHASE_SHIFTER_DESCRIPTION, THERMO_OPTIC_PHASE_SHIFTER_LABEL,
                                 strip_waveguide_modes_spec, thermo_optic_phase_shifter_spec)
from .solvers.modes_2d import (MODE_PERMITTIVITY_ARRAYS, MODE_PERMITTIVITY_SLOTS, MODE_POLARIZATION, ModePhysics,
                               bend_factor_message, bend_overlap_result, bend_reference, mode_dispersion_result,
                               mode_table_result)
from .solvers.modes_fem import FEMModePhysics
from .wavelength_rerun import WAVELENGTH_RERUN_HELP, follow_wavelength_setting

_TYPE_NAME = 'em_modes'
# THERMAL_NOISE_STUDY solves em_modes first: its modes give heat's mode-pair noise weightings
# EM types that may share a thermal_noise model with em_modes: they solve the same cross-section at k_z = 0
_CROSS_SECTION_ILLUMINATION_TYPES = ('em_fdfd_ez', 'em_fdfd_hz')

# ---- settings ----
_BC_HELP = ' '.join((
    CPML_BC_HELP,
    'Mode-solve CPML: stretch s = kappa + sigma / (alpha + j omega eps0), pml_* grading; a mode tail reaching it gains '
    'a small artificial loss (Im n_eff, see pml_fraction); modes with > half their |H|^2 in PML cells are dropped.',
    PERIODIC_BC_HELP,
    'Walls and mirrors sit on the inner face of the outermost cell (a ghost: each component centred along that axis '
    'takes -1 (pec, antisymmetric) or +1 (pmc, symmetric) times its inner neighbour; components on the plane free '
    '(pec) or 0 (pmc)): half a cell off the em_fdtd_ez pec / em_fdtd_hz pmc walls, so a guide between two pec walls of '
    'an n-cell domain is n - 2 cells wide. Mirrors add their ghost outside the domain (plane = domain edge): symmetric '
    '= E even (PMC plane), antisymmetric = E odd (PEC plane). A mirror through a symmetric guide halves the unknowns '
    'and keeps one parity: on x_lo, antisymmetric keeps E_x even (quasi-TE, e.g. TE0 of a strip), symmetric E_y even '
    '(quasi-TM).',
))
_WAVELENGTH_HELP = (
    'Vacuum wavelength of a mode_analysis solve (k0 = 2 pi / lambda0); materials enter at that omega (sigma_e and '
    'poles as complex eps). frequency_domain solves its own wavelengths instead (validation info when this is not the '
    'default; n_eff versus wavelength: mode_dispersion). Mesh: >= 10 (better 20) cells per lambda0 / |n| and, in '
    'metals, >= 2 (better 4) per skin depth lambda0 / (2 pi |Im n|) (validation checks both); a 220 nm silicon core '
    'needs ~20 nm cells (or refinement) for n_eff to ~1e-2. Typical 1.31e-6 or 1.55e-6 m.')
_SETTINGS = boundary_settings_params(_BC_HELP) + (
    Param('wavelength', 'float', DEFAULT_WAVELENGTH, label='Wavelength', unit='m', min=0.0, min_exclusive=True,
          follows_parameters=True,
          help=_WAVELENGTH_HELP + WAVELENGTH_RERUN_HELP,
          tip='Vacuum wavelength at which the modes are computed, in metres: 1.55e-6 for 1550 nm.\n\n'
              "A 'Frequency domain' study ignores it and computes the modes at its own list of wavelengths. The mesh "
              'needs at least 10 cells per wavelength inside every material.'),
    Param('n_modes', 'int', 4, label='Number of modes', min=1, max=100,
          help='Modes kept per solve: the eigen-solve finds the 2 n_modes + 10 beta^2 nearest the target (k0 '
               'n_eff_guess)^2 (n_modes + 4 on a lossless cross-section without bend or n_eff_guess, back to 2 n_modes '
               '+ 10 when PML modes leave too few), drops PML modes (> half their |H|^2 in PML) and ranks by descending '
               'Re(beta^2) (= descending Re n_eff), ties by descending Im. With a cpml face guided modes come first '
               '(mode_table column guided), then the leaky ones; while fewer than n_modes guided modes are known the '
               'search goes on at lower indices (up to 6 more shifts, each a factorisation) down to the index where '
               'radiation into the surroundings starts. Fewer guided modes than n_modes: a run-log warning says whether '
               'no more exist. 2-10 typical.',
          tip='How many modes to compute, from the most strongly guided one down.\n\n'
              'Fewer may be found when the guide supports fewer; the log then says so. 2 to 10 is typical.'),
    Param('n_eff_guess', 'float', None, label='Effective index guess', unit='1', min=0.0, min_exclusive=True,
          optional=True,
          help='Shift-invert target sigma = (k0 n_eff_guess)^2: the modes with n_eff^2 nearest it. Empty: the largest '
               'Re sqrt(eps mu) over non-PEC cells and all three components at the solve wavelength (before any bend '
               'map): the most strongly guided modes; the search then reaches the lower ones by itself (n_modes). Set it '
               'near the expected value for a surface plasmon or a leaky mode far below the core index, or to skip the '
               'modes above it: those are not looked for.',
          tip='Effective index near which the modes are searched.\n\n'
              'Empty searches below the highest refractive index of the cross-section, which finds the most strongly '
              'guided modes. Set it to reach higher-order modes.'),
    Param('mode_number', 'int', 1, label='Displayed mode', min=1,
          help='Rank (see n_modes) of the mode shown after the study: Results.field and the GUI view, state fields '
               'e_intensity / sz, selected = True in mode_table. frequency_domain shows that rank at every wavelength '
               '(no tracking unless follow_mode is set; mode_dispersion follows by overlap). > n_modes is a '
               'validation error; when fewer modes are found the last one is shown (run-log warning).',
          tip='Which mode the field view shows after the run: 1 is the most strongly guided one.\n\n'
              'Every mode is also stored as its own snapshot.'),
    Param('group_index', 'bool', False, label='Compute group index',
          help='Group index n_g = C0 d(Re beta) / d(omega) of every mode by a central difference in omega (relative '
               'step 1e-3), materials re-evaluated (pole chi and sigma_e: material dispersion included; plain eps_r has '
               'none). Tensor meshes: at each step one short shift-invert search per cluster of close modes, shifted to '
               'their own beta (one factorisation each), modes followed by overlap; a mode lost there, a line_block '
               'shifted solver, or a main solve cheaper than those searches: a full eigen-solve per step (~3x the '
               'time); triangles: first-order perturbation of the pencil, two more assemblies. Off: n_group NaN.',
          tip='Also compute the group index of every mode, which sets the speed of light pulses in the guide.\n\n'
              'Adds two short solves per mode on a rectangular grid, a little longer on a triangle mesh.'),
    Param('dispersion', 'bool', False, label='Compute dispersion',
          help='Group-velocity dispersion of every mode from a five-point frequency stencil: the modes are followed by '
               'overlap (below 0.9: NaN, run-log warning) to omega (1 + s h), s = +-1, +-2 (h = dispersion_step), '
               'materials re-evaluated at each omega (Drude / Lorentz poles and sigma_e: material dispersion '
               'included; a plain eps_r has none, so give a Sellmeier material as Lorentz poles). Central differences '
               'of Re beta: beta1 and n_group = C0 beta1 fourth order (replaces the group_index difference), beta2 = '
               'd^2 beta / d omega^2 [s^2/m] fourth order, beta3 [s^3/m] second order, D = -(2 pi C0 / lambda^2) '
               'beta2 [ps/(nm km)] (> 0 anomalous); mode_table / mode_dispersion columns beta2, '
               'dispersion_parameter, beta3 (NaN when off), ring_dispersion D_int. Cost: four more solves per solve '
               'as group_index makes them (tensor: targeted short searches or full ones; triangles: full solves). '
               'Accuracy: the stencil error falls as h^4 while the eigen round-off (~1e-11 relative in beta) grows '
               'as 1 / h^2; see dispersion_step. Discretisation: beta2 comes from the solved beta(omega), so the mesh '
               'must resolve the mode well (waveguide dispersion is a small difference of large terms: check by '
               'refining).',
          tip='Also compute how the group velocity changes with the wavelength (GVD: beta2 and D in ps/(nm km)) for '
              'every mode, the number that sets pulse broadening and frequency-comb design.\n\n'
              'Adds four solves per wavelength. Material dispersion counts only for materials given as poles.'),
    Param('dispersion_step', 'float', DEFAULT_DISPERSION_STEP, label='Dispersion step', unit='1',
          min=DISPERSION_STEP_LIMITS[0], max=DISPERSION_STEP_LIMITS[1], soft_min=DISPERSION_STEP_SOFT_LIMITS[0],
          soft_max=DISPERSION_STEP_SOFT_LIMITS[1], soft_consequence=DISPERSION_STEP_CONSEQUENCE,
          help='Relative omega step h of the dispersion stencil (used only with dispersion). Truncation error of beta2 '
               '~ h^4 omega^4 beta^(6) / 90, of beta3 ~ h^2; round-off of beta2 ~ 5 e / (h omega)^2 for a beta error '
               'e ~ 1e-11 beta. 1e-2 (default) keeps both near 1e-5 of beta2 for silica fibres and silicon wires; '
               'lower it (3e-3) near a resonance of a material pole or an anticrossing, raise it (2e-2) when beta2 is '
               'tiny (near zero dispersion) and noisy. Each solve spans omega (1 +- 2 h): modes must stay guided '
               'there.',
          tip='Relative frequency step of the dispersion stencil: 0.01 means the modes are also solved at 1 % and 2 % '
              'above and below the frequency.\n\nKeep the default unless the results look noisy.'),
    Param('bend_radius', 'float', 0.0, label='Bend radius', unit='m',
          help='Signed radius R of a guide bent in the xz plane (0 = straight), around the y axis (rings in the chip '
               'plane, y vertical). R > 0: centre of curvature at x_ref - R (outer side +x); R < 0: at x_ref + |R| '
               '(outer side -x); x_ref = bend_reference_x; radius r = |R| s, s = 1 + (x - x_ref) / R. n_eff refers to '
               'the radius at x_ref: angular propagation constant (ring azimuthal order) nu = beta R = k0 n_eff R. '
               'Bend radiation toward the outer side shows as Im n_eff < 0 / loss_db_per_cm: keep a cpml face and '
               'cladding there (validation warns otherwise) and set pml_kappa_max 1 (the default 15 reflects grazing '
               'radiation). s > 0 over the whole grid incl. PML and a non-periodic x '
               'axis are required (validation errors). Typical 5e-6 to 1e-4 m.',
          tip='Radius of a bend of the waveguide, in metres; 0 means straight.\n\n'
              'Positive values bend toward -x, so light leaks toward +x; keep an absorbing layer on that side.'),
    Param('bend_reference_x', 'float', None, label='Bend reference x', unit='m', optional=True,
          help='x (physical frame) where s = 1: the radius n_eff refers to, usually the guide centre. Empty: size_x / '
               '2. Unused when bend_radius = 0.',
          tip='Horizontal position where the bend radius is measured, usually the waveguide centre.\n\n'
              'Empty uses the middle of the domain.'),
    Param('bend_model', 'choice', 'exact', label='Bend model', choices=BEND_MODELS,
          choice_labels=(('exact', 'Exact (cylindrical coordinates)'), ('conformal', 'Conformal map (approximate)')),
          help="Unused when bend_radius = 0. 'exact': the bend written as a straight guide in (x, y, R phi): eps "
               'diag(s, s, 1/s), mu diag(s, s, 1/s), so the true bend mode to discretisation order while the centre of '
               'curvature lies outside the grid; E_x, E_y, H_x, H_y are the physical E_r, E_y, H_r, H_y, E_z, H_z = s x '
               "the physical E_phi, H_phi; power and overlaps use the straight formulas. 'conformal': the approximate "
               'bend-loss map, every eps component times s^2, mu untouched: error second order in w / R (w = mode '
               'width; e.g. -5e-4 relative in n_eff for a 50 um metal-rimmed ring at 1.55 um).',
          tip='How the bend is computed: exactly, or by the older approximate conformal map.\n\n'
              'Keep the exact model unless comparing with the approximation.'),
    Param('discretization', 'choice', 'quadratic', label='Discretization', choices=tuple(DISCRETIZATION_ORDERS),
          choice_labels=(('quadratic', 'Quadratic'), ('linear', 'Linear')),
          help='Element order on a triangles mesh (tensor meshes use the Yee cross-section). quadratic (industry '
               'standard): second-order Nedelec for E_x, E_y, P2 Lagrange for E_z (Lee-Sun-Cendes mixed form, no '
               'spurious modes), curved edges isoparametric, so circles and ellipses follow the mesh; linear: Whitney '
               '/ P1 on straight elements, cheaper, error ~h^2 instead of ~h^4 in beta^2. ~7 (quadratic) or 2 (linear) '
               'unknowns per element; shift-invert by the eigen solver (host SuperLU; factorization cudss: GPU LDL^T '
               f'of the complex symmetric pencil; {HOST_DIRECT_NAMES}: host MUMPS / PARDISO LDL^T; _mixed: complex64 '
               'with one float64 refinement per solve, ARPACK to 1e-6, beta^2 from float64 Rayleigh quotients, error ~ '
               'the square of the vector error). Materials one value per element (at its centroid). pec / '
               'antisymmetric faces fix tangential E on the window edge, pmc / symmetric are natural (mirror plane = '
               'window edge, no ghost); a cpml face gets mesh pml_layers structured element layers, pml_cells x the '
               'maximum element size thick, pml_* stretch, pec outer side (pml_kappa_max 1 suits leaky modes, a '
               'large one evanescent tails; it is lowered where a stretched element would exceed half (linear) or one '
               '(quadratic) wavelength of the densest material there, which gives modes of single elements: the run log '
               'names the value used); pec_domain removes its elements (E = 0 on their outline). On triangles '
               'periodic faces, bend_radius, bend_overlap, a line_block shifted solver and thermal_noise '
               '/ optomechanics / quantum_noise studies are validation errors; no subpixel smoothing or conformal '
               'boundaries.',
          tip='Order of the finite elements when the mesh is made of triangles: quadratic is far more accurate per '
              'element, linear is cheaper.\n\nUnused on a rectangular-cell mesh.'),
) + bloch_params(
    'Used only when both faces of this axis are periodic: Bloch modes of the periodic cross-section, F(s + L) = F(s) '
    'exp(-j k L) per meshed period L along the axis (fields ~ exp(j (omega t - beta z))), e.g. a photonic-crystal '
    'fibre supercell or a waveguide array at phase step k L; k and k + 2 pi / L are the same state. Phased operator '
    'wrap entries (same cost, operator no longer symmetric); displayed centre fields carry the phase across the wrap. '
    'Validation errors with shg_overlap (2 omega modes would need 2 k) and thermal_noise / optomechanics / '
    'quantum_noise studies (overlaps assume k = 0). Typical: pi / L (first zone edge).',
    'Phase step of the mode from one period of the cross-section to the next along {axis}, in radians per metre, '
    'for periodic edges.\n\n0 means no phase step. pi divided by the period is the largest distinct step.') + (
    Param('follow_mode', 'int', 0, label='Follow mode', min=0,
          help='0: off, modes are numbered by effective index in every solve. k >= 1: mode k of the first solve is '
               'followed by its field through a parameter sweep (wavelength, width, thickness, etch, ...) and the '
               'wavelengths of a run, and keeps the number k in every solve, also where others cross it (TE / TM): row '
               'k of mode_table, n_eff_<k>, mode_dispersion, shg_overlap (pump_mode k), ring_dispersion, roughness, '
               'bend and fibre results and snapshot k belong to that one mode; the other modes keep their order. '
               'mode_table then has two more columns: rank (place by effective index) and followed_share (share of '
               'the followed field, |c_ab c_ba| / |c_aa c_bb| with c_ab = 1/2 int (E_a x H_b*).z dA; 1 = the same '
               'field). A sweep compares with the nearest sweep value at which the mode was found; where the mesh '
               f'changed the earlier field is read at its nearest points. Share below {SAME_MODE:g}: a warning (an '
               f'avoided crossing, where two modes mix); below {OTHER_MODE:g}: the mode is lost and that value fails '
               '(NaN in the sweep table), later ones look for the last field found. Two modes within 1e-6 of one '
               'index, of which a solver gives any mix: their common share. A frequency_domain run that loses it '
               'fails (mode_dispersion alone gives NaN there). Errors: k above n_modes, parity_sectors, a parameter '
               'study.',
          tip='Keep the number of one mode through a parameter sweep, recognised by its field, so that every table '
              'and derived value of that number shows the same mode even where others cross it.\n\n'
              '0: off. Otherwise the number of the mode at the first value of the sweep.\n\n'
              'Take steps that change the field little; the log and the mode table tell how much of the field was '
              'recognised.'),
)

# ---- material vocabulary (definition_common.em_material_params; em_modes reads eps_xx, eps_yy and eps_zz) ----
_COMPLEX_EPS = ('Solved with the complex value at the solve wavelength: this - j sigma_e / (omega eps0) + chi(omega) '
                'of every Drude / Lorentz pole (exp(+j omega t): loss Im < 0, giving Im n_eff < 0).')
_BACKGROUND = ('For a dispersive material it is the background eps_inf (an explicit permittivity wins over the Drude '
               'eps_inf). A state-dependent value (e.g. of T) is rewritten once after the background solve, before the '
               'mode solve.')
_FACE_VALUE = ('the width-weighted mean of the two cells sharing that face (solver_defaults.subpixel_smoothing '
               'averages interface faces anisotropically, undamped poles included)')
_MATERIAL_PROPERTIES = em_material_params('modes', {
    'eps_r': ('Isotropic: eps_xx, eps_yy, eps_zz unless the material sets a component (it wins). n^2 of a lossless '
              'dielectric: silica ~2.085, silicon ~12.1 at 1.55 um. E_z sees the cell value, E_x / E_y on the +x / +y '
              f'cell faces {_FACE_VALUE}. {_COMPLEX_EPS} {_BACKGROUND}'),
    'eps_zz': ('Component along the guide, the one E_z sees at the cell centres; overrides eps_r for E_z. Uniaxial, '
               'optic axis along the guide: eps_zz = n_e^2, eps_r = n_o^2.'),
    'eps_xx': ('The one E_x sees on the +x cell faces (face mean as eps_r); overrides eps_r for E_x. E.g. x-cut lithium '
               'niobate at 1.55 um: eps_xx 4.571 = n_e^2, eps_r 4.889 = n_o^2.'),
    'eps_yy': ('The one E_y sees on the +y cell faces (face mean as eps_r); overrides eps_r for E_y. Optic axis along '
               'y: eps_yy = n_e^2.'),
    'sigma_e': ('All three E components gain -j sigma_e / (omega eps0): Im n_eff < 0, loss_db_per_cm > 0. Weak '
                'absorber of index n, extinction kappa: sigma_e = 2 n kappa omega eps0; metals: a Drude pole, not '
                'their DC conductivity.'),
    'mu_r': ('Real, 1 for optical materials; H_x (+y face), H_y (+x face), H_z (+x+y corner) take the value of their '
             'cell. Solved as mu_r - j sigma_m / (omega mu0).'),
    'sigma_m': 'mu_r gains -j sigma_m / (omega mu0) on H_x, H_y, H_z (artificial absorbers only).',
}, tips={'eps_zz': ('Permittivity for the electric field along z, the direction the light travels.\n\n'
                    "When set it replaces 'Relative permittivity' for that direction.")})
_GYRATION_HELPS = {
    'gyration_x': (
        'Gyration g_x of a material magnetised along x (across the guide): eps_ij += j e_ijk g_k (exp(+j omega t)), '
        'so eps_yz = -eps_zy = j g_x, eps_zx = -eps_xz = j g_y; Hermitian for real g, sign flips with the '
        'magnetisation. Not in the mode solve: each mode gets the first-order non-reciprocal shift delta_beta = '
        'beta_forward - beta_backward = -(omega eps0 / P) integral [g_x Im(conj(E_y) E_z) + g_y Im(conj(E_z) E_x)] dA '
        '(Mizumoto / Shintaku; P = 1 W, mode toward +z): scalar output delta_beta_<k>, mode_table column delta_beta; '
        'error ~g^2 relative (the ~g^2 n_eff change is not computed). E_y couples to E_z, so g_x shifts quasi-TM '
        'modes (E along y), and only where the guide is not mirror symmetric across y (magneto-optic cladding on one '
        'side, or opposite magnetisations: push-pull). L_pi = pi / |delta_beta|. Ce:YIG at 1550 nm (library ce_yig, '
        'n ~ 2.2): |g| ~ 0.009 (g = theta_F lambda n / pi, theta_F ~ -4500 deg/cm); the sign is the material\'s. '
        'Never subpixel-smoothed (cell-centre staircase): put magneto-optic interfaces on cell edges. The same guide '
        'drawn in plane for em_fdfd_hz: (x, y, z) here = (z, y, -x) there, so gyration_x = -gyration_z. '
        'Allocated only when a material sets it. Validation errors: a y_lo / y_hi mirror face (its image reverses the '
        'magnetisation), a bend, a triangles mesh, any other EM type (em_fdfd_hz takes gyration_z, '
        'em_fdfd_3d on tetrahedra all three).'),
    'gyration_y': (
        'Gyration g_y of a material magnetised along y: as gyration_x with x and y swapped: E_x couples to E_z, so it '
        'shifts quasi-TE modes (E along x) where the guide is not mirror symmetric across x; an x_lo / x_hi mirror '
        'face is a validation error.'),
}
_GYRATION_TIP = ('Strength of the magneto-optic effect of a material magnetised along {axis}, such as cerium-doped '
                 'yttrium iron garnet: light then travels with a slightly different effective index forward and '
                 'backward, the effect behind optical isolators. Usually empty.\n\n'
                 'About 0.009 for cerium-doped garnet at 1550 nm; reversing the magnetisation flips its sign.')
_GYRATION_PROPERTIES = tuple(
    Param(name, 'float', 0.0, label=f'Gyration, {axis} (magneto-optic)', unit='1', field_dependent=True,
          expands_to=(name,), help=_GYRATION_HELPS[name], tip=_GYRATION_TIP.format(axis=axis))
    for name, axis in (('gyration_x', 'x'), ('gyration_y', 'y')))

# ---- features ----
_MODE_SCALARS = (
    'n_eff (Re beta / k0), n_eff_imag (< 0 = loss; exp(+j omega t), exp(-j beta z)), loss_db_per_cm = -20 log10(e) '
    'Im(beta) / 100 (> 0 for lossy or leaky modes), n_group (C0 d(Re beta) / d(omega); NaN unless group_index or '
    'dispersion, or when the mode was not followed to the shifted frequencies, run-log warning), te_fraction = int '
    '|E_x|^2 dA / int (|E_x|^2 + |E_y|^2) dA (1 = E along x, e.g. quasi-TE of a strip on a substrate parallel to xz), '
    'effective_area = (int |E|^2 dA)^2 / int |E|^4 dA [m^2] (all three components at the cell centres, '
    'nonlinear-optics definition; whole mode incl. mirror images, as the 1 W normalisation), pml_fraction (share of '
    'the |H|^2 in PML cells: kept modes < 0.5; above ~1e-2 the PML shapes the mode: widen the cladding), delta_beta '
    '(beta_forward - beta_backward [1/m] of gyration_x / gyration_y materials; 0 without them), beta2 (d^2 Re beta / '
    'd omega^2 [s^2/m], > 0 normal dispersion), dispersion_parameter (D = -(2 pi C0 / lambda^2) beta2 [ps/(nm km)], '
    '> 0 anomalous), beta3 (d^3 Re beta / d omega^3 [s^3/m]) (these three NaN unless the dispersion setting), guided '
    '(1: Re n_eff above the index where radiation into the surroundings behind a cpml face starts, the largest slab-mode '
    'or bulk index along the edge of the window, and pml_fraction <= 0.1; 0: a leaky mode or one of the layer, whose '
    'index and loss depend on the window; without cpml every propagating mode is guided)')
_MODE_TABLE_DESCRIPTION = (
    "Modes of the last solve (frequency_domain: the last wavelength). Result 'table', one row per mode, ranked as "
    f'n_modes: mode_number, {_MODE_SCALARS}, selected (the mode_number setting), with follow_mode also rank and '
    'followed_share; extras wavelength [m], selected_mode, followed_mode. '
    "n_eff in a sweep: scalar output <physics>_n_eff_<k>; any other column: derived value source '<physics>.<this "
    "feature>', expression = column name, operation at, at = mode_number - 1 (row index).")
_MODE_DISPERSION_DESCRIPTION = (
    "Scalars of one mode versus vacuum wavelength. Result 'xy' (x = wavelength [m], ascending; one point per solved "
    'wavelength, a mode_analysis study gives one; a re-solved wavelength keeps its latest), series = the mode_table '
    'scalar columns (n_eff, n_eff_imag, loss_db_per_cm, n_group, te_fraction, effective_area, pml_fraction, '
    'delta_beta, beta2, dispersion_parameter, beta3, guided) and overlap (|overlap| with the mode followed at the '
    'previous solve, 1 at the first; well below 1 = the mode changed character or crossed another); extras frequency [Hz], '
    'wavelength [m], mode_number. The first solve finding mode_number modes picks that rank; later solves follow the '
    'largest overlap, keeping identity where modes swap order (solve order: the frequency_domain wavelengths list, '
    'else wavelength_start to wavelength_stop). NaN rows while the mode is not found.')
_MODE_DISPERSION_PARAMS = (
    Param('mode_number', 'int', 1, label='Mode number', min=1,
          help='Rank (as mode_table) of the followed mode at the first solve that finds that many modes; later solves '
               'follow it by overlap.',
          tip='Which mode to follow across the wavelengths: 1 is the most strongly guided one at the first '
              'wavelength.\n\nThe same mode is then followed even where two modes swap order.'),
)


_SHG_TEXT = (
    'Coupled-mode second-harmonic generation of a 3D waveguide from its cross-section modes, on tensor and triangles '
    "meshes, with or without mirror faces. Result 'xy' versus pump vacuum wavelength [m] (one point per solve): after "
    'every em_modes solve at omega it solves n_harmonic_modes modes at 2 omega (same materials at their own 2 omega '
    'values, mesh, walls, bend, eigen solver) and computes the overlap of the pump mode with each. harmonic_mode '
    'empty: the series belong to the guided 2 omega mode of the largest overlap (without a guided one: of all), else '
    'to that number. Series: n_eff_pump, n_eff_harmonic, delta_beta = Re beta(2 omega) - 2 Re beta(omega) [1/m], '
    'coherence_length = pi / |delta_beta| and poling_period = 2 pi / |delta_beta| [m] (NaN at delta_beta = 0), overlap '
    '= |kappa| [V^2/W^1.5], kappa = int conj(e_2w) . (d : e_w e_w) dA over the selected domains (1 W modes; physical E '
    'at the cell centres or at quadrature points of the triangles), efficiency = (omega eps0 / 2)^2 |kappa|^2 [%/(W '
    'cm^2)] (P_2w = efficiency P_w^2 L^2 phase matched, times sinc^2(delta_beta L / 2) otherwise; a plane-wave mode of '
    'area A gives 8 pi^2 d^2 / (eps0 c n_w^2 n_2w lambda^2 A)), efficiency_qpm = (2 / pi)^2 efficiency (first-order '
    'QPM, 50 % duty), last harmonic_mode, harmonic_te_fraction, harmonic_guided (of the chosen mode: a step shows a '
    'change of mode, which the run log also warns of) and group_velocity_mismatch = (n_g(2 omega) - n_g(omega)) / c '
    '[s/m] (pulses of length tau walk off after tau / |it|; group indices from the stored energy, no further solve). '
    "Table of every 2 omega mode of the last solve: Results.rows('<physics>', '<feature>'), a list of dicts (raw: "
    "result['table'] = columns, units, rows): harmonic_mode, n_eff, n_eff_imag, guided, te_fraction, shape (e.g. TE00: "
    'larger transverse E component, its sign changes along x and y), overlap, efficiency, delta_beta, poling_period, '
    'group_velocity_mismatch, parity (mirror faces only), ring_order and ring_overlap (ring_crystal fixed), '
    'ring_coupling (bend), chosen; per sweep value: Results.sweep_rows. Guided modes first, each group by descending '
    'n_eff. Convention: exp(j (omega t - beta z)), P(2 omega)_i = eps0 sum_jk d_ijk E_j E_k, d = chi2 / 2 as Voigt '
    'd_il in MODEL axes (x, y cross-section, z along the guide). No d_il typed: the d_il of the library material under '
    "the selection, turned as its index data: c axis along x for '<name>_x_cut' entries (crystal x up, guide along "
    'crystal y), along y for entries with c out of the chip, along z (the guide) otherwise; the log gives them in '
    'model axes with the wavelength they were measured at (used unchanged at any other one, warning beyond 10 %). '
    'Typed values replace all of them, e.g. x-cut lithium niobate, TE modes: d11 = d33(LN) ~ -2.5e-11 m/V, d12 = d13 = '
    'd31(LN) ~ -4.6e-12 m/V. The mesh must resolve the 2 omega modes (>= 10 cells per lambda / (2 n): validation '
    'warns, an auto mesh is sized for it); loss enters only through Re beta. Mirror faces: E_j E_k has one parity '
    'whatever the pump mode, so each d_ijk couples to one parity of 2 omega modes; one 2 omega solve per parity that d '
    'has entries of (x-cut or z-cut crystals of class 3m: two about x), all in one table. Bloch k != 0 is a validation '
    'error. Bend: kappa is the physical overlap per arc length at bend_reference_x (where delta_beta and L are '
    'measured): exact integrates s dA with E_phi = E_z / s, conformal s^2 dA with the fields taken as physical (exact '
    'for E along y). ring_coupling = g [rad/s], series and table, of a ring resonator of radius |bend_radius| with one '
    'pump and one 2 omega resonance: H = hbar g (b a^dag^2 + b^dag a^2), |a|^2, |b|^2 photons: db/dt = -j g a^2, da/dt '
    '= -2 j g a^dag b (the g of nonlinear_mode_coupling); g = sqrt(hbar omega / 2) (omega eps0 / 2) |kappa| v_g(omega) '
    'sqrt(v_g(2 omega) / (2 pi |R|)), for amplitudes normalised to energy (|a|^2 in J) g / sqrt(hbar omega / 2) [1/(s '
    'J^1/2)]. It holds when the azimuthal orders match (azimuthal_mismatch = delta_beta R = 0 for a crystal that turns '
    'with the guide or a z-cut one, ring_mismatch = 0 for a fixed one); a ring poled at first order with 50 % duty has '
    '2 / pi of it. ring_crystal local: d in the local frame (x radial, y vertical, z along the guide), turning with '
    'the guide: right for terms invariant under rotations about y (d33, d31, d15 of a z-cut crystal, c axis along y); '
    'validation warns when d is not. ring_crystal fixed (bend only; x- or y-cut ring): d given at the reference '
    'cross-section (phi = 0), crystal fixed while the guide turns about y: local d(phi) = Q(phi) Q Q : d, Q rows (cos '
    'phi, 0, sin phi), (0, 1, 0), (-sin phi, 0, cos phi), phi = z / R (signed R, z the arc at x_ref); kappa(phi) = '
    'sum_m=-3..3 kappa_m exp(j m phi) (exact from 8 azimuths), order m phase matched when delta_beta R + m = 0. Extra '
    'series: azimuthal_mismatch = delta_beta R [1] (nu_2w - 2 nu_w), ring_order m* = round(-delta_beta R) (NaN when '
    '|m*| > 3), ring_mismatch = delta_beta + m* / R [1/m], ring_overlap = |kappa_m*|, ring_efficiency = (omega eps0 / '
    '2)^2 |kappa_m*|^2 [%/(W cm^2)] (0 when |m*| > 3; P_2w = ring_efficiency P_w^2 L^2 sinc^2(ring_mismatch L / 2) '
    'over an arc L), ring_overlap_minus3 .. ring_overlap_plus3 = |kappa_m| [V^2/W^1.5]; ring_coupling then takes '
    'kappa_m* (0 when |m*| > 3), the largest overlap is that of the largest |kappa_m|, and overlap / efficiency stay '
    'those at phi = 0. E.g. x-cut LN, TE: kappa(phi) ~ cos^3 phi: orders +-1 (3/8) and +-3 (1/8) of kappa(0).')


def _shg_params():
    """Mode choice, the 2 omega solve and the 18 model-axis d_il."""
    return (
        Param('pump_mode', 'int', 1, label='Pump mode', min=1,
              help='Rank (as mode_table) of the pump mode of each em_modes solve; must not exceed n_modes.',
              tip='Which computed mode carries the pump light: 1 is the most strongly guided one.'),
        Param('harmonic_mode', 'int', None, label='Second-harmonic mode', min=1, optional=True,
              help='Number of the 2 omega mode of the series in the table of the feature (guided ones first, by '
                   'descending n_eff); must not exceed n_harmonic_modes. Empty: at each solve the guided mode with the '
                   'largest overlap, and a run-log warning where that becomes another mode. A number follows no mode '
                   'either: the order changes with geometry and wavelength.',
              tip='Which mode at the doubled frequency receives the generated light.\n\n'
                  'Empty takes the one that couples best to the pump. A number picks it from the list of all modes '
                  'found there, 1 being the most strongly guided one.'),
        Param('n_harmonic_modes', 'int', 4, label='Modes at the second harmonic', min=1, max=100,
              help='Modes kept by the 2 omega solve (as n_modes; with mirror faces per parity). Only modes found are '
                   'compared, so enough to include the phase-matched one: a guide with one pump mode often has 10 at 2 '
                   'omega.',
              tip='How many modes to compute at the doubled frequency.\n\n'
                  'The guide carries more modes there than at the pump, and only the computed ones are compared.'),
        Param('harmonic_n_eff_guess', 'float', None, label='Second-harmonic index guess', unit='1', min=0.0,
              min_exclusive=True, optional=True,
              help='n_eff_guess of the 2 omega solve; empty = the largest index of the cross-section at 2 omega.',
              tip='Effective index near which the second-harmonic modes are searched; empty searches below the highest '
                  'refractive index.'),
        Param('ring_crystal', 'choice', 'local', label='Crystal around the ring', choices=RING_CRYSTALS,
              choice_labels=(('local', 'Turns with the guide'), ('fixed', 'Fixed in the chip (x- or y-cut ring)')),
              help="'local': d_il in the guide's local frame everywhere. 'fixed' (bent guides only, validation error "
                   'otherwise): d_il at the reference cross-section, crystal fixed while the guide turns, so phase '
                   'matching picks an azimuthal order m = -3..3 (ring_* series; see the feature).',
              tip='How the crystal axes behave around a ring.\n\n- Turns with the guide: the crystal looks the same '
                  'from every point of the ring, for example a crystal axis pointing up out of the chip.\n- Fixed in '
                  'the chip: the crystal axis lies in the chip plane, so the guide sees it from a changing angle as it '
                  'goes around; the results then also list the ring phase matching.'),
        # one help for all 18 (no name in it), so describe prints them as one entry
        *(Param(name, 'float', 0.0, label=name, unit='m/V',
                help='Voigt d_il in model axes: i = polarisation component, l = field pair (1, 2, 3 = x, y, z; 4 yz, '
                     '5 xz, 6 xy); 1 pm/V = 1e-12 m/V. All 18 left 0: the values of the library material under the '
                     'selection, turned to its cut; one typed value replaces them all.',
                tip=f'Nonlinear coefficient {name} in metres per volt (x, y across the guide, z along it): 1 pm/V is '
                    '1e-12.\n\nLeave all of them 0 to use the values of the library material.')
          for name in VOIGT_NAMES),
    )


def _shg_d_tensor(spec, feature_spec, values):
    """(d (3, 3, 3) [m/V] in model axes, text on its library source, '' for typed values) of shg_overlap values; typed
    d_il win over the library's; ValueError when there are neither."""
    if any(values.get(name) for name in VOIGT_NAMES):
        return voigt_tensor(values), ''
    name, data, d_tensor = library_d_tensor(spec, feature_spec.selection)
    axis = f'c axis along {data.optic_axis}' if data.optic_axis else 'crystal axes along the model axes'
    return d_tensor, (f"d of library material '{name}' (class {data.crystal_class}, {axis}; measured by second-harmonic "
                      f'generation of {data.wavelength * 1e6:.4g} um, used unchanged)')


def _apply_shg_overlap(ctx, solver, feature_spec, values, selection):
    try:
        d_tensor, source = _shg_d_tensor(ctx.spec, feature_spec, values)
    except ValueError as exc:   # validation has warned
        d_tensor, source = voigt_tensor(values), f'no d ({exc})'
    return solver.add_shg_overlap(d_tensor, ctx.domain_mask(selection.entities), values['pump_mode'],
                                  values['harmonic_mode'], values['n_harmonic_modes'], values['harmonic_n_eff_guess'],
                                  values['ring_crystal'], source)


def _shg_solve_counts(settings_values, context) -> list:
    """2 omega solves per pump solve of each enabled shg_overlap (estimates): one per harmonic parity that its d couples
    to (mirror faces)."""
    axes = sorted({face[0] for face in FACES if settings_values.get(f'bc_{face}') in MIRROR_SIGNS})
    counts = []
    for feature in context.physics_spec.features:
        if not feature.enabled or feature.type != 'shg_overlap':
            continue
        try:
            values = resolve_values(_shg_params(), feature.params, context.parameters)
            counts.append(len(parity_tensors(_shg_d_tensor(context.spec, feature, values)[0], axes)))
        except (ValueError, TypeError):   # no d: one solve; values that do not resolve are reported by validation
            counts.append(1)
    return counts


def _mesh_wavelengths(spec, physics_spec, settings_values, parameters, registry):
    """Wavelengths [m] the mesh must resolve: the solved ones and, with an shg_overlap, half of each; None as
    all_solved_wavelengths."""
    wavelengths = all_solved_wavelengths(spec, physics_spec, settings_values, parameters, registry)
    if not wavelengths or not any(feature.enabled and feature.type == 'shg_overlap' for feature in physics_spec.features):
        return wavelengths
    return [*wavelengths, *(0.5 * wavelength for wavelength in wavelengths)]


def _shortest_mesh_wavelength(spec, physics_spec, settings_values, parameters, registry):
    """PhysicsType.shortest_wavelength: min of _mesh_wavelengths, or None."""
    wavelengths = _mesh_wavelengths(spec, physics_spec, settings_values, parameters, registry)
    return min(wavelengths) if wavelengths else None


def _converted_wavelengths(spec, physics_spec, settings_values, parameters, registry):
    """Pump and harmonic wavelengths [m] of an shg_overlap feature (None without one): em_unset_values converted."""
    if not any(feature.enabled and feature.type == 'shg_overlap' for feature in physics_spec.features):
        return None
    pumps = all_solved_wavelengths(spec, physics_spec, settings_values, parameters, registry) or ()
    return [wavelength / harmonic for wavelength in pumps for harmonic in (1, 2)]


def _validate_shg_overlap(vctx, physics_spec, feature_spec, values):
    """Errors: pump_mode above n_modes, harmonic_mode above n_harmonic_modes, a fixed ring crystal without a bend; the
    library d_il (library_issues); warnings: no d_il at all, a crystal that does not turn with a ring."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    settings = vctx.values(EM_MODES.settings, raw_settings(physics_spec))
    if settings is not None:
        if values['pump_mode'] > settings['n_modes']:
            issues.append(Issue('error', path, f"pump_mode {values['pump_mode']} exceeds n_modes {settings['n_modes']}"))
        mirrors = [face for face in ('x_lo', 'x_hi') if settings.get(f'bc_{face}') in MIRROR_SIGNS]
        if mirrors and settings['bend_radius'] != 0.0:
            issues.append(Issue('error', path, f"{' / '.join(mirrors)} is a mirror face while bend_radius is set: a bent "
                                               'guide is not symmetric about a plane across its radius, so the overlap '
                                               'would be that of no real ring; model the whole cross-section'))
        if values['ring_crystal'] == 'fixed' and settings['bend_radius'] == 0.0:
            issues.append(Issue('error', path, "ring_crystal 'fixed' needs a bent guide (bend_radius != 0): a straight "
                                               'guide sees the crystal from one direction only; use local'))
    if values['harmonic_mode'] is not None and values['harmonic_mode'] > values['n_harmonic_modes']:
        issues.append(Issue('error', path, f"harmonic_mode {values['harmonic_mode']} exceeds n_harmonic_modes "
                                           f"{values['n_harmonic_modes']}"))
    try:
        d_tensor, source = _shg_d_tensor(vctx.spec, feature_spec, values)
    except ValueError as exc:
        return issues + [Issue('warning', path, 'every d_il is 0 and there are no library values, so the efficiency is 0 '
                                                f'(delta_beta and the indices are still reported): {exc}')]
    if source:
        issues += library_issues(vctx.spec, path, feature_spec.selection, 2,
                                 resolved_solved_wavelengths(vctx, physics_spec, EM_MODES))
    if settings is not None and settings['bend_radius'] != 0.0 and values['ring_crystal'] == 'local':
        share = turning_share(d_tensor)
        if share > _TURNING_SHARE:
            issues.append(Issue('warning', path, 'the crystal of a chip does not turn with the ring, and this d '
                                                 f'changes by up to {100.0 * share:.2g} % of its largest entry with the '
                                                 "azimuth: ring_crystal 'local' holds for one short arc; for the whole "
                                                 "ring (phase matching, ring_coupling) use 'fixed'"))
    return issues


def _shg_memory_estimate(values, n_selected_cells, mesh, context):
    """Host arrays of ShgOverlapMonitor._harmonic_modes: the 2 omega modes of every parity (kept until the next solve
    for the comparison with it), the reader's points and materials at both frequencies, the fields of the pump and one
    2 omega mode there and the products of the overlap tensor in the selection; the 2 omega factor is built after the pump
    solve's is freed, so the physics estimate covers it."""
    from .mode_fields import QUADRATURE_DEGREE   # estimates only
    from ...fem.quadrature import triangle_rule
    settings = resolve_values(EM_MODES.settings, raw_settings(context.physics_spec), context.parameters)
    n_solves = max(_shg_solve_counts(settings, context))   # of several features the largest: an upper figure
    n_modes = n_solves * int(values.get('n_harmonic_modes', 4))
    n_cells = int(mesh.n_cells)
    if mesh.kind == TRIANGLE_MESH:
        per_cell, order = len(triangle_rule(QUADRATURE_DEGREE).weights), DISCRETIZATION_ORDERS[settings['discretization']]
        mode_bytes = fem_mode_bytes(mesh, order)
        # 4 per element at omega, 2 omega and the steps of their group indices, and the bases at the points
        materials = 6 * 4 * COMPLEX128_BYTES * n_cells + sample_basis_bytes(n_cells, order, per_cell)
    else:
        per_cell, mode_bytes = 1, 6 * COMPLEX128_BYTES * n_cells
        materials = 2 * 7 * COMPLEX128_BYTES * n_cells
    points = per_cell * n_cells
    return MemoryEstimate.from_items((), build_extra=n_cells, host_items=[   # build: the device selection mask
        (f'shg_overlap 2 omega modes (2 x {n_modes}: this solve and the one before)', 2 * n_modes * mode_bytes),
        ('shg_overlap points (x, y, weight, cell, energy slopes) and materials', 10 * FLOAT64_BYTES * points + materials),
        ('shg_overlap fields of two modes (12 x complex128) at the points', 12 * COMPLEX128_BYTES * points),
        ('shg_overlap products in the selection (17 x complex128)',
         17 * COMPLEX128_BYTES * per_cell * int(n_selected_cells)), ('shg_overlap selection', n_cells)])


_BEND_OVERLAP_TEXT = (
    "Straight-to-bend junction of a bent guide (bend_radius != 0, validation error otherwise). Result 'table' of the "
    'last solve (frequency_domain: the last wavelength): after every em_modes solve it solves the same cross-section '
    'straight (same materials, walls, eigen solver; n_straight_modes near straight_n_eff_guess) and pairs each bent '
    'mode with the straight mode of largest power coupling overlap = |c_bs c_sb| / |c_bb c_ss|, c_ab = 1/2 int (E_a x '
    'H_b*).z dA (bent transverse fields = the physical E_r, E_y, H_r, H_y in both bend models). Columns: mode_number '
    '(bent rank), n_eff, n_eff_imag (bent, referred to bend_reference_x), straight_mode, n_eff_straight, overlap (1 = '
    'perfect), junction_loss_db = -10 log10(overlap) (one junction, ~1 / R^2 for large R; a ring coupler or S-bend has '
    'two per transition), overlap_same_rank (straight mode of the same rank, NaN when fewer found); extras wavelength '
    '[m], n_straight_found. The junction is centred: the outward shift of the bent mode (compensable by a lateral '
    'offset) counts as loss.')
_BEND_OVERLAP_PARAMS = (
    Param('n_straight_modes', 'int', 4, label='Straight modes', min=1, max=100,
          help='Modes kept by the straight solve (as n_modes).',
          tip='How many modes of the straight guide to compute for the comparison.'),
    Param('straight_n_eff_guess', 'float', None, label='Straight index guess', unit='1', min=0.0,
          min_exclusive=True, optional=True,
          help='n_eff_guess of the straight solve; empty = the largest index of the cross-section.',
          tip='Effective index near which the straight-guide modes are searched; empty searches below the highest '
              'refractive index.'),
)


def _apply_bend_overlap(ctx, solver, feature_spec, values, selection):
    return solver.add_bend_overlap(values['n_straight_modes'], values['straight_n_eff_guess'])


def _validate_bend_overlap(vctx, physics_spec, feature_spec, values):
    """Error for a straight guide (bend_radius 0)."""
    settings = vctx.values(EM_MODES.settings, raw_settings(physics_spec))
    if settings is not None and settings['bend_radius'] == 0.0:
        return [Issue('error', feature_path(physics_spec, feature_spec),
                      'bend_overlap needs a bent guide: set bend_radius != 0 (a straight guide matches itself)')]
    return []


def _bend_overlap_memory_estimate(values, n_selected_cells, mesh):
    """Host: the straight modes (6 complex128 fields each, kept until the next solve); the straight factor is built
    after the bent solve's is freed, so the physics estimate covers it."""
    n_modes = int(values.get('n_straight_modes', 4))
    return MemoryEstimate.from_items((), host_items=[
        (f'bend_overlap straight modes ({n_modes} x 6 components)', 6 * n_modes * COMPLEX128_BYTES * int(mesh.n_cells))])


_ROUGHNESS_TEXT = (
    'Scattering loss of every mode from sidewall / surface roughness of the selected domains (the waveguide core), '
    "volume-current method. Result 'table' of the last solve (frequency_domain: the last wavelength), one row per "
    'mode: mode_number, n_eff, roughness_loss_db_per_cm (power, dB/cm), roughness_alpha (power attenuation [1/m]); '
    'extras wavelength [m], cladding_index, n_walls, n_faces, sigma [m], correlation_length [m], autocorrelation. '
    'Model: each wall (a straight run of Yee faces between a selected and an unselected cell) moves by f(z) along its '
    'normal, f stationary random with variance rms_roughness^2 and the chosen autocorrelation of length '
    'correlation_length, the same over the wall height (vertical striations, as etched sidewalls), independent between '
    'walls. The moved shell is a sheet of dipoles from the solved mode (tangential E and normal D, Johnson et al. '
    '2002) radiating into a homogeneous medium of cladding_index (the core and substrate are ignored for the scattered '
    'light: the Payne-Lacey / Marcuse approximation; with an oxide substrate and air top cladding expect a factor ~2 '
    'uncertainty). alpha = sum over walls of the radiated power per length / mode power; first order in sigma (sigma '
    '<< the wavelength in the core and the wall height; the n_eff change and back-scatter into guided modes are not '
    'computed, radiation only). A wall spanning a periodic axis is infinite along it (a slab: exactly Payne-Lacey, '
    'self-test em_modes_roughness_slab; the period must stay below lambda / cladding_index). Tensor meshes only, '
    'straight guides (model_check overrides: the straight-guide formula on the bent mode), no mirror faces, Bloch k = '
    '0, no wall next to a pec_domain (validation / run-time errors). Mesh: '
    'the fields at the wall decide alpha (~E^2 there): resolve the core edge (~10 nm cells for silicon wires, or '
    'subpixel smoothing). Cost: per mode and wall an angular sum over its faces (~(64 + 2 k extent + 16 k L_c) polar '
    'angles), small beside the solve.')
_ROUGHNESS_PARAMS = (
    Param('rms_roughness', 'float', 3e-9, label='RMS roughness', unit='m', min=0.0, min_exclusive=True,
          help='sigma: RMS displacement of a rough wall [m]. Etched silicon wires 1e-9 - 5e-9 m, polished or '
               'reflowed 0.3e-9 - 1e-9 m. alpha scales as sigma^2.',
          tip='Average size of the roughness of the waveguide edges, in metres: 3e-9 for 3 nanometres.'),
    Param('correlation_length', 'float', 50e-9, label='Correlation length', unit='m', min=0.0, min_exclusive=True,
          help='L_c: correlation length of the roughness along the guide [m], typically 20e-9 - 100e-9 m (etched '
               'sidewalls). The loss peaks for L_c near 1 / (beta - n_cladding k0).',
          tip='Typical length of one bump of the roughness along the waveguide, in metres: 50e-9 for 50 nanometres.'),
    Param('autocorrelation', 'choice', 'exponential', label='Autocorrelation', choices=AUTOCORRELATIONS,
          choice_labels=(('exponential', 'Exponential'), ('gaussian', 'Gaussian')),
          help='R(u) = sigma^2 exp(-|u| / L_c) (exponential, spectrum 2 sigma^2 L_c / (1 + L_c^2 Omega^2): the usual '
               'fit of measured sidewalls) or sigma^2 exp(-u^2 / L_c^2) (gaussian, sqrt(pi) sigma^2 L_c exp(-L_c^2 '
               'Omega^2 / 4)).',
          tip='Statistical shape of the roughness; exponential fits most measured etched waveguides.'),
    Param('walls', 'choice', 'vertical', label='Rough walls', choices=WALL_SETS,
          choice_labels=(('vertical', 'Sidewalls (normal along x)'), ('horizontal', 'Top and bottom (normal along y)'),
                         ('all', 'All walls')),
          help="Which walls of the selected domains are rough: 'vertical' = the sidewalls (x-normal faces; y is "
               "vertical, the chip plane is xz), 'horizontal' = top and bottom (y-normal), 'all' = both, each wall "
               'independent with the same statistics. Top / bottom surfaces of a real film are smoother (deposition '
               'or polishing): give them their own feature with a lower rms_roughness.',
          tip='Which edges of the waveguide are rough: the etched side walls usually dominate.'),
    Param('cladding_index', 'float', None, label='Cladding index', unit='1', min=0.0, min_exclusive=True,
          optional=True,
          help='Index of the homogeneous medium the scattered light radiates into. Empty: sqrt(Re eps) of the cells '
               'outside the walls when they all agree (else a run-time error asking for it). Use the dominant '
               'cladding, e.g. 1.444 for oxide.',
          tip='Refractive index of the material around the waveguide that the scattered light escapes into; empty '
              'takes it from the cells next to the walls.'),
)


def _apply_roughness_loss(ctx, solver, feature_spec, values, selection):
    return solver.add_roughness_loss(ctx.domain_mask(selection.entities), values['rms_roughness'],
                                     values['correlation_length'], values['autocorrelation'], values['walls'],
                                     values['cladding_index'],
                                     model_check=reported_elsewhere())   # validation judged the bend


def _whole_cross_section_issues(vctx, physics_spec, feature_spec, name, periodic_ok):
    """Errors of roughness_loss / fibre_coupling (tensor meshes: the feature's grids): mirror faces, Bloch k != 0
    (roughness), periodic faces (fibre); overridable refusal of a bend (roughness)."""
    path = feature_path(physics_spec, feature_spec)
    settings = vctx.values(EM_MODES.settings, raw_settings(physics_spec))
    issues = []
    if settings is None:
        return issues
    mirrors = [face for face in FACES if settings.get(f'bc_{face}') in MIRROR_SIGNS]
    if mirrors:
        issues.append(Issue('error', path, f"{name} needs the whole cross-section, but {', '.join(mirrors)} is a "
                                           'mirror; model the guide whole (pec, pmc or cpml faces)'))
    if not periodic_ok and 'periodic' in (settings['bc_x_lo'], settings['bc_y_lo']):
        issues.append(Issue('error', path, f'{name} needs a non-periodic cross-section: the fibre spot is a single, '
                                           'unrepeated field'))
    if periodic_ok and bloch_active_axes(settings):
        issues.append(Issue('error', path, f'{name} needs Bloch k = 0; set bloch_kx / bloch_ky to 0'))
    if settings['bend_radius'] != 0.0 and name == 'roughness_loss':
        issues.append(refusal_issue(vctx.spec, path, BEND_MESSAGE, BEND_CONSEQUENCE))
    return issues


def _validate_roughness_loss(vctx, physics_spec, feature_spec, values):
    """Errors: mirror faces, Bloch k != 0; overridable refusal: a bend; warning: rms_roughness >= correlation_length."""
    issues = _whole_cross_section_issues(vctx, physics_spec, feature_spec, 'roughness_loss', periodic_ok=True)
    if values['rms_roughness'] >= values['correlation_length']:
        issues.append(Issue('warning', feature_path(physics_spec, feature_spec),
                            f"rms_roughness {values['rms_roughness']:.3g} m >= correlation_length "
                            f"{values['correlation_length']:.3g} m: the first-order (small slope) model does not "
                            'hold'))
    return issues


def _roughness_memory_estimate(values, n_selected_cells, mesh):
    """Host: the E-point permittivities of one record and one angular chunk (roughness_loss.roughness_loss_bytes)."""
    return MemoryEstimate.from_items((), build_extra=int(mesh.n_cells),   # build: the device selection mask
                                     host_items=roughness_loss_bytes(int(mesh.n_cells)))


_SENSITIVITY_TEXT = (
    'How every effective index changes with the permittivity and with the walls of the selected domains, to first order '
    "from the solved fields: one run instead of two per dimension. Result 'table' of the last solve (frequency_domain: "
    'the last wavelength), one row per mode: mode_number, n_eff, dn_deps = d n_eff / d eps_r of the selected domains, '
    'dn_dindex = d n_eff / d n of their material (for a temperature or a fabrication error of the index: times dn), '
    'and per metre of shift, outward from the domains, of the walls that look toward -x, +x, -y, +y: dn_dx_lo, '
    'dn_dx_hi, dn_dy_lo, dn_dy_hi; dn_dwidth = (dn_dx_lo + dn_dx_hi) / 2 (a width that grows on both sides), dn_dgrow '
    '(every wall moved outward along its normal, as by an over- or under-etch). The thickness of a film: dn_dy_hi of '
    'the film; the etch depth of a rib: - dn_dy_hi of the slab beside it (select that domain; a wall between equal '
    'materials adds 0). Slanted walls count by their normal. extra wavelength [m]. d beta = omega eps0 int d_eps (E_t^2 '
    '- E_z^2) dA / (2 int (E x H)_z dA); walls by E along them and the normal D (Johnson et al. 2002), real part, loss '
    'included. Valid while the change is small: two modes close in index that the change couples, and degenerate pairs '
    '(whose mix is arbitrary), need two runs. NaN for a mode with no power or more than 1 % of its energy in the '
    'absorbing layer. With a mirror face the image moves too. Errors: a bend, Bloch k != 0, a wall next to a pec_domain, '
    'a crystal turned in the cross-section on triangles. Against two runs of a 0.4 x 0.6 um '
    'strip of index 2.2 at 1 um: triangles of 0.15 um 1 to 2 % on the walls and 1e-5 in dn_deps; grids with '
    'solver_defaults.subpixel_smoothing 3 % at 50 nm cells, 1 % at 25 nm (without it the normal field at a wall is '
    'first order: 6 % at 25 nm). A slanted wall of a grid is a staircase of x- and y-normal faces: use triangles.')


def _apply_index_sensitivity(ctx, solver, feature_spec, values, selection):
    return solver.add_index_sensitivity(ctx.domain_mask(selection.entities))


def _sensitivity_memory_estimate(values, n_selected_cells, mesh):
    """Host, grids: the E-point permittivities of one record; triangles hold the walls alone (nothing booked)."""
    items = [] if mesh.kind == TRIANGLE_MESH else [
        ('index_sensitivity permittivities of the E points (complex128)', roughness_loss_bytes(int(mesh.n_cells))[0][1])]
    return MemoryEstimate.from_items((), host_items=items)


def _validate_index_sensitivity(vctx, physics_spec, feature_spec, values):
    settings = vctx.values(EM_MODES.settings, raw_settings(physics_spec))
    if settings is None:
        return []
    path, issues = feature_path(physics_spec, feature_spec), []
    if settings['bend_radius'] != 0.0:
        issues.append(Issue('error', path, 'index_sensitivity is computed for straight guides only: set bend_radius 0'))
    if bloch_active_axes(settings):
        issues.append(Issue('error', path, 'index_sensitivity needs Bloch k = 0; set bloch_kx / bloch_ky to 0'))
    return issues


_FIBRE_TEXT = (
    "Butt coupling of every mode into a fibre facing the chip facet (edge coupler). Result 'table' of the last solve "
    '(frequency_domain: the last wavelength), one row per mode: mode_number, n_eff, coupling (power coupling '
    'efficiency, 0..1), coupling_loss_db = -10 log10(coupling), fibre_x / fibre_y (fibre centre [m]) and with a scan '
    'best_coupling, best_offset_x / best_offset_y [m] (from the centre) and tolerance_1db_x / tolerance_1db_y (full '
    'width [m] of the lateral offset keeping the loss within 1 dB of the best, through the best point; NaN when the '
    'scan does not reach 1 dB); extras wavelength, fibre_mode, polarization, fibre_mode_field_diameter [m], v_number, '
    'with a scan offset_x / offset_y [m] and alignment_map (n_modes, n, n) of the coupling. Coupling = |c_wf c_fw| / '
    '|c_ww c_ff| (as mode_overlap), the fibre mode a paraxial field psi(r) e_p with a flat phase front (fibre facet at '
    'its waist) and H = (n / eta0) z x E: eta = |sum E_p psi dA sum psi H_q* dA| / (|sum (E x H*).z dA| int psi^2 dA), '
    'int psi^2 dA analytic over the whole plane (fibre light beyond the window cannot couple), the mode summed over '
    'its own Yee points (exact Poynting normalisation of the solved mode, PML cells included). Ignored: Fresnel '
    'reflection at the facet (index matching; else times 1 - R), a gap, tilt. Fibre: gaussian psi = exp(-r^2 / w^2), w '
    '= mode_field_diameter / 2, or step_index LP01 (core_radius a, numerical_aperture: V = k0 a NA, u J1(u) / J0(u) = '
    'w K1(w) / K0(w), J0 in the core, K0 outside; V > 2.405 is multimode: validation warning, LP01 still used). SMF-28 '
    'at 1550 nm: MFD ~10.4e-6 m, a = 4.1e-6 m, NA 0.14. Tensor meshes only, no mirror or periodic faces. The window '
    'must hold the fibre spot overlap region: the guide mode decides the sum, so a window a few mode widths wide '
    'suffices even for a large fibre.')
_FIBRE_PARAMS = (
    Param('fibre_mode', 'choice', 'gaussian', label='Fibre mode', choices=FIBRE_MODES,
          choice_labels=(('gaussian', 'Gaussian (mode-field diameter)'), ('step_index', 'Step-index fibre (LP01)')),
          help="'gaussian': psi = exp(-r^2 / w^2), w = mode_field_diameter / 2 (lensed fibres, Gaussian beams, "
               "datasheet MFD). 'step_index': the exact LP01 of core_radius and numerical_aperture at each solve "
               'wavelength (Marcuse\'s Gaussian fit within ~1 % of it for 1.2 < V < 2.4).',
          tip='How the fibre mode is described: by its mode-field diameter from the datasheet, or by the core radius '
              'and numerical aperture of a step-index fibre.'),
    Param('mode_field_diameter', 'float', 10.4e-6, label='Mode-field diameter', unit='m', min=0.0,
          min_exclusive=True,
          help="Gaussian fibre (fibre_mode 'gaussian'): 1/e^2 intensity diameter 2 w [m]. SMF-28: 10.4e-6 m at 1550 "
               'nm, 9.2e-6 m at 1310 nm; ultra-high-NA fibres ~3e-6 - 4e-6 m; lensed fibres 2e-6 - 3e-6 m.',
          tip='Diameter of the fibre mode in metres, from the fibre datasheet: 10.4e-6 for standard single-mode fibre '
              'at 1550 nm.'),
    Param('core_radius', 'float', 4.1e-6, label='Core radius', unit='m', min=0.0, min_exclusive=True,
          help="Step-index fibre (fibre_mode 'step_index'): core radius a [m]. SMF-28: 4.1e-6 m.",
          tip='Radius of the fibre core in metres: 4.1e-6 for standard single-mode fibre.'),
    Param('numerical_aperture', 'float', 0.14, label='Numerical aperture', unit='1', min=0.0, min_exclusive=True,
          max=1.0,
          help="Step-index fibre: NA = sqrt(n_core^2 - n_clad^2). SMF-28: 0.14. V = 2 pi a NA / lambda0.",
          tip='Numerical aperture of the fibre, from its datasheet: 0.14 for standard single-mode fibre.'),
    Param('polarization', 'choice', 'x', label='Fibre polarisation', choices=FIBRE_POLARIZATIONS,
          choice_labels=(('x', 'Along x (quasi-TE)'), ('y', 'Along y (quasi-TM)')),
          help="Direction of the fibre mode's E: 'x' couples E_x / H_y of the guide mode (quasi-TE of a guide on a "
               "substrate parallel to xz), 'y' E_y / H_x. The other polarisation's coupling is a separate feature.",
          tip='Direction of the electric field of the fibre light: along x for the usual TE waveguide modes.'),
    Param('fibre_x', 'float', None, label='Fibre centre x', unit='m', optional=True,
          help='x of the fibre axis [m] (physical frame, 0 at the window edge). Empty: the power centroid of each '
               'mode.',
          tip='Horizontal position of the fibre axis in metres; empty centres the fibre on each mode.'),
    Param('fibre_y', 'float', None, label='Fibre centre y', unit='m', optional=True,
          help='y of the fibre axis [m]. Empty: the power centroid of each mode.',
          tip='Vertical position of the fibre axis in metres; empty centres the fibre on each mode.'),
    Param('scan_range', 'float', 0.0, label='Offset scan range', unit='m', min=0.0,
          help='Half width of a square scan of lateral fibre offsets [m] around the fibre centre (0 = no scan). The '
               'best coupling, its offset and the 1 dB tolerances come from it; a few mode-field radii, e.g. 5e-6 m, '
               'reaches the 1 dB points.',
          tip='How far the fibre is moved sideways and up and down to map the alignment tolerance, in metres; 0 '
              'computes the centred position only.'),
    Param('scan_points', 'int', 21, label='Offset scan points', min=3, max=201,
          help='Scan offsets per axis (odd, so the centre is one of them): scan_points^2 couplings per mode, each a '
               'sum over the mode (gaussian: two matrix products for the whole scan; step_index: point by point).',
          tip='Number of fibre positions per direction in the alignment scan; must be odd.'),
)


def _fibre_of(values):
    """FibreMode (gaussian) or a callable wavelength -> FibreMode (step_index LP01) of the feature values."""
    if values['fibre_mode'] == 'gaussian':
        return gaussian_fibre(values['mode_field_diameter'])
    core_radius, aperture = values['core_radius'], values['numerical_aperture']
    return lambda wavelength: step_index_fibre(core_radius, aperture, wavelength)


def _apply_fibre_coupling(ctx, solver, feature_spec, values, selection):
    return solver.add_fibre_coupling(_fibre_of(values), values['polarization'], values['fibre_x'], values['fibre_y'],
                                     values['scan_range'], values['scan_points'])


def _validate_fibre_coupling(vctx, physics_spec, feature_spec, values):
    """Errors: mirror or periodic faces, an even scan_points; warning: a multimode step-index fibre at the shortest
    solved wavelength."""
    path = feature_path(physics_spec, feature_spec)
    issues = _whole_cross_section_issues(vctx, physics_spec, feature_spec, 'fibre_coupling', periodic_ok=False)
    if values['scan_points'] % 2 == 0:
        issues.append(Issue('error', path, f"scan_points {values['scan_points']} must be odd (the centre is a scan "
                                           'point)'))
    wavelengths = resolved_solved_wavelengths(vctx, physics_spec, EM_MODES)
    if values['fibre_mode'] == 'step_index' and wavelengths:
        wavelength = min(wavelengths)
        v_number = 2.0 * math.pi / float(wavelength) * values['core_radius'] * values['numerical_aperture']
        if v_number > LP11_CUTOFF_V:
            issues.append(Issue('warning', path, f'the step-index fibre has V = {v_number:.3g} > {LP11_CUTOFF_V:.4g} '
                                                 f'at {float(wavelength):.4g} m: it is multimode there; only LP01 is '
                                                 'coupled'))
    return issues


def _fibre_memory_estimate(values, n_selected_cells, mesh):
    """Host: one record's weighted fields, LP01 chunk and alignment maps (fibre_coupling.fibre_coupling_bytes)."""
    points = int(values['scan_points']) if values['scan_range'] > 0.0 else 1
    return MemoryEstimate.from_items((), host_items=fibre_coupling_bytes(
        int(mesh.n_cells), points, values['fibre_mode'] == 'step_index'))


_RING_TEXT = (
    'Integrated dispersion of a ring resonator from the dispersion setting (validation error without it): the '
    'resonances omega_mu = omega_0 + D1 mu + D2 mu^2 / 2 + D3 mu^3 / 6 around the solve frequency omega_0 of mode '
    'mode_number (rank of the last solve, no tracking), mu the relative azimuthal mode number, from the stencil '
    'derivatives of beta at the ring radius R: the inverse of mu(omega) = R beta(omega), D1 = 1 / (R beta1) (FSR), D2 '
    "= -beta2 / (R^2 beta1^3), D3 = (3 beta2^2 - beta1 beta3) / (R^3 beta1^5). Result 'xy' versus mu = -mu_max .. "
    'mu_max: series d_int = (D2 mu^2 / 2 + D3 mu^3 / 6) / (2 pi) [Hz] (D_int, the frequency-comb solver input) and '
    'frequency = omega_mu / (2 pi) [Hz]; extras fsr = D1 / (2 pi), d2 = D2 / (2 pi), d3 = D3 / (2 pi) [Hz], '
    'azimuthal_order (nu = beta R, not rounded), ring_radius [m], frequency_0 [Hz], wavelength [m], n_eff, '
    'mode_number. R: ring_radius, or |bend_radius| of a bent guide (beta then refers to bend_reference_x: put it at '
    'the radius the ring is quoted at). A straight-guide solve ignores the bend of the ring (fine for R >> the mode '
    'width; else solve with bend_radius). Accuracy: a Taylor expansion in mu: D3 mu^3 is second-order accurate (the '
    'stencil beta3), and terms beyond mu^3 (beta4) are dropped, so keep mu_max D1 within ~the stencil span 2 h '
    'omega_0.')
_RING_PARAMS = (
    Param('mode_number', 'int', 1, label='Mode number', min=1,
          help='Rank (as mode_table) of the ring mode at each solve (follow_mode keeps it one mode); must not exceed '
               'n_modes.',
          tip='Which computed mode circulates in the ring: 1 is the most strongly guided one.'),
    Param('ring_radius', 'float', None, label='Ring radius', unit='m', min=0.0, min_exclusive=True, optional=True,
          help='Ring radius R [m] at which beta is quoted. Empty: |bend_radius| (validation error for a straight '
               'guide).',
          tip='Radius of the ring resonator in metres; empty uses the bend radius of the guide.'),
    Param('mu_max', 'int', 50, label='Largest relative mode number', min=1, max=100000,
          help='The table spans mu = -mu_max .. mu_max (2 mu_max + 1 points).',
          tip='How many ring resonances on each side of the centre one to list.'),
)


def _apply_ring_dispersion(ctx, solver, feature_spec, values, selection):
    return solver.add_ring_dispersion(values['mode_number'], values['ring_radius'], values['mu_max'])


def _validate_ring_dispersion(vctx, physics_spec, feature_spec, values):
    """Errors: no dispersion setting, mode_number above n_modes, no radius (straight guide without ring_radius)."""
    path = feature_path(physics_spec, feature_spec)
    settings = vctx.values(EM_MODES.settings, raw_settings(physics_spec))
    if settings is None:
        return []
    issues = []
    if not settings['dispersion']:
        issues.append(Issue('error', path, "ring_dispersion needs the em_modes setting 'dispersion' (its stencil "
                                           'gives beta1 - beta3)'))
    if values['mode_number'] > settings['n_modes']:
        issues.append(Issue('error', path, f"mode_number {values['mode_number']} exceeds n_modes "
                                           f"{settings['n_modes']}"))
    if values['ring_radius'] is None and settings['bend_radius'] == 0.0:
        issues.append(Issue('error', path, 'ring_dispersion of a straight guide needs ring_radius (or a bend_radius)'))
    return issues


def _apply_mode_table(ctx, solver, feature_spec, values, selection):
    return solver.add_mode_table()


def _apply_mode_dispersion(ctx, solver, feature_spec, values, selection):
    return solver.add_mode_dispersion(values['mode_number'])


_FEATURES = (
    FeatureType('mode_table', 'Mode table', 'monitor', None, result_kind='table',
                description=_MODE_TABLE_DESCRIPTION,
                summary='Lists every computed mode with its effective index, loss, polarisation and size. Use it for '
                        'derived values such as the effective index of the first mode in a parameter sweep.',
                apply=_apply_mode_table, result=object_result(mode_table_result), grids=BOTH_GRIDS),
    FeatureType('mode_dispersion', 'Mode dispersion', 'monitor', None, params=_MODE_DISPERSION_PARAMS,
                result_kind='xy', description=_MODE_DISPERSION_DESCRIPTION,
                summary="Follows one mode across the wavelengths of a 'Frequency domain' study: effective index, loss "
                        'and polarisation versus wavelength.',
                apply=_apply_mode_dispersion, result=object_result(mode_dispersion_result), grids=BOTH_GRIDS),
    FeatureType('shg_overlap', 'Second-harmonic overlap', 'monitor', 'domain', params=_shg_params(),
                result_kind='xy', description=_SHG_TEXT,
                summary='Second-harmonic generation in a long waveguide from its modes: the conversion efficiency in '
                        'percent per watt and square centimetre, the phase mismatch and the poling period for quasi '
                        'phase matching. The selected domains are the nonlinear crystal.',
                apply=_apply_shg_overlap, result=object_result(shg_overlap_result), validate=_validate_shg_overlap,
                memory_estimate=_shg_memory_estimate, memory_estimate_context=True, grids=BOTH_GRIDS),
    FeatureType('bend_overlap', 'Straight-to-bend overlap', 'monitor', None, params=_BEND_OVERLAP_PARAMS,
                result_kind='table', description=_BEND_OVERLAP_TEXT,
                summary='Loss at the junction between a straight and a bent waveguide: how well each bent mode '
                        'matches the modes of the same guide without the bend, in percent and in decibels.',
                apply=_apply_bend_overlap, result=object_result(bend_overlap_result),
                validate=_validate_bend_overlap, memory_estimate=_bend_overlap_memory_estimate),
    FeatureType('roughness_loss', 'Roughness scattering loss', 'monitor', 'domain', params=_ROUGHNESS_PARAMS,
                result_kind='table', description=_ROUGHNESS_TEXT,
                summary='Loss of every mode from rough waveguide walls, in dB/cm, from the roughness amplitude and '
                        'correlation length. Select the waveguide core.',
                apply=_apply_roughness_loss, result=object_result(roughness_loss_result),
                validate=_validate_roughness_loss, memory_estimate=_roughness_memory_estimate),
    FeatureType('fibre_coupling', 'Fibre coupling', 'monitor', None, params=_FIBRE_PARAMS,
                result_kind='table', description=_FIBRE_TEXT,
                summary='How much light of each mode couples into an optical fibre butted against the chip edge, '
                        'with an optional map of the coupling versus fibre position for the alignment tolerance.',
                apply=_apply_fibre_coupling, result=object_result(fibre_coupling_result),
                validate=_validate_fibre_coupling, memory_estimate=_fibre_memory_estimate),
    FeatureType('ring_dispersion', 'Ring integrated dispersion', 'monitor', None, params=_RING_PARAMS,
                result_kind='xy', description=_RING_TEXT,
                summary='Free spectral range and integrated dispersion of a ring resonator built from the guide: '
                        'how far each ring resonance sits from an evenly spaced comb. Needs the dispersion setting.',
                apply=_apply_ring_dispersion, result=object_result(ring_dispersion_result),
                validate=_validate_ring_dispersion, grids=BOTH_GRIDS),
    FeatureType('index_sensitivity', 'Index sensitivity', 'monitor', 'domain',
                result_kind='table', description=_SENSITIVITY_TEXT,
                summary='How much the effective index of every mode changes with the refractive index, width, '
                        'thickness or etch of the selected domains, from one run. Use it for tolerances and tuning.',
                apply=_apply_index_sensitivity, result=object_result(index_sensitivity_result),
                validate=_validate_index_sensitivity, memory_estimate=_sensitivity_memory_estimate,
                grids=BOTH_GRIDS),
    FeatureType('pec_domain', 'Perfect electric conductor', 'domain_condition', 'domain',
                description='E_z = 0 in cells whose centre lies in the domains, E_x / E_y = 0 on faces between two '
                            'such cells (eps^-1 = 0), staircased. With solver_defaults.conformal_boundaries '
                            '(Dey-Mittra on the projected Yee cell) the drawn outline instead: E_z = 0 at the bisected '
                            'wall distance along each centre link into the metal, H_z takes the free lengths of its '
                            'E_x / E_y edges over the free dual-cell area (free fractions >= 0.02); links and dual '
                            'cells crossing a pec / pmc / mirror wall plane stay staircased. Triangles: elements whose '
                            'centroid lies in the domains leave the unknowns, tangential E and E_z = 0 on their '
                            'outline (curved outlines isoparametric with quadratic).',
                summary='Turns the selected domains into a perfect metal, following the mesh cells. Use it for '
                        'idealised metal walls or hollow metal waveguides.',
                apply=apply_pec, memory_estimate=pec_memory_estimate(0), grids=BOTH_GRIDS),
    INDEX_SHIFT,   # definition_mode_shift
    modes_loss_budget_feature(),
    cavity_drive_feature('modes'),
    quantum_readout_feature('modes'),
)

# ---- type ----
_DESCRIPTION = (
    'Full-vector finite-difference eigenmodes of a waveguide cross-section: xy is the cross-section (x right, y up), '
    'the guide runs along z; fields ~ exp(j (omega t - beta z)), n_eff = beta / k0, so lossy / leaky modes have Im '
    'n_eff < 0. Projected 3D Yee cell (transverse-H formulation, Fallahkhair, Li and Murphy, JLT 2008): E_z at cell '
    'centres, E_x, H_y on +x faces, E_y, H_x on +y faces, H_z at the +x+y corner; eps_zz (array eps_r) the cell value, '
    'eps_xx / eps_yy on faces the width-weighted mean of the two cells, mu the cell value '
    '(solver_defaults.subpixel_smoothing at interfaces: E_x / E_y faces 1 / (n^2 <1/eps> + (1 - n^2) / <eps>), n the '
    'in-plane normal component, E_z cells the area mean <eps>); all complex at the solve wavelength. A h = beta^2 B h '
    'for h = eta0 (H_x, H_y), shift-invert Arnoldi around (k0 n_eff_guess)^2 on the host (scipy; 2 unknowns per cell '
    "incl. PML; validation warns near and refuses beyond the factor size limit). Role 'eigen' arpack_shift_invert "
    '(tolerance, subspace_size, factorization: Automatic = cudss on the gpu backend of a tensor mesh, else superlu; '
    'superlu = host LU under the size limit; cudss = GPU LU without size limit, guarded by free device memory; '
    f'{HOST_DIRECT_NAMES} = host MUMPS / PARDISO under the size limit; _mixed factorizations only on '
    "triangles: this operator is not complex symmetric). Role 'shifted': Automatic = that eigen factor; line_block "
    'factors the shift-invert operators on its backend (grid rows or columns, a periodic axis inside the blocks, two '
    'periodic axes an error; mixed or double, refined against complex128), batching the omega and group_index '
    'omega (1 +- 1e-3) operators and frequency_domain wavelengths, up to 8 per batch within 60 % of free memory; a '
    'rejected solve is redone on the eigen factor (run-log warning); shg_overlap / bend_overlap take the eigen factor. '
    'Modes are dropped '
    '(> half their |H|^2 in PML) and ranked as n_modes. Each carries 1 W, P = 1/2 Re int (E x H*).z dA, phased so its '
    'dominant transverse E is real positive at its peak (the lowest-index cell of mirror-equal peaks). Degenerate '
    'pairs (HE11 of a round fibre, TE11 / TM11 of a metal pipe) come back as arbitrary, not necessarily orthogonal, '
    'combinations. Outputs (the displayed mode = mode_number setting, at cell centres, face / corner components '
    'averaged): components = real parts (E_z and H_z of a lossless guide are imaginary, so theirs is ~0), on request '
    '(read live, or stored by the study setting stored_fields) <component>_re, _im, _abs, _phase; '
    'Results.mode_fields(mode): the complex E and H of any mode at points with integration weights, for overlap '
    'integrals; sz = 1/2 Re(E_x H_y* - E_y H_x*) (power flow along z; its window integral '
    'equals 1 W only to discretisation order and misses any PML share); state fields e_intensity and sz. No absorbed '
    'power: not an em_heat_joule source. Studies: mode_analysis (one solve at the wavelength setting after any '
    'background heat / current solve, one snapshot per mode), frequency_domain (one solve per wavelength). '
    'In a stationary or time_dependent study beside other physics the modes are solved once, with the index at the '
    'start: their light drives em_modes_currents_light, and the feature index_shift follows their index to first '
    'order. '
    'heat_em_thermo_optic rewrites eps_zz, eps_xx, eps_yy. xy is a cross-section, so em_modes cannot share a model '
    'with em_fdtd_* / em_fdfd_* (validation error), except em_fdfd_ez / _hz as the k_z = 0 illumination in a '
    'thermal_noise study. Triangles mesh: finite elements of the discretization setting (Lee-Sun-Cendes mixed form, '
    'complex symmetric with PML / loss), one material value per element, a structured PML ring, the same outputs on '
    'a display raster (state fields per element) and the same table / dispersion results; refusals under '
    "discretization. Instance usually 'modes'.")


def _create(ctx, physics_spec, settings_values):
    """ModePhysics (tensor grid) or FEMModePhysics (triangle mesh: its walls from the settings) at the first solved
    wavelength with its dispersive poles and their background permittivity written into eps_r (= eps_zz), eps_xx,
    eps_yy; never finalizes."""
    if ctx.domain.grid_kind == TRIANGLE_MESH:
        solver = FEMModePhysics(ctx.domain, fdfd_domain_requirements(settings_values).boundary_config,
                                wavelength=first_solved_wavelength(ctx, settings_values),
                                n_modes=settings_values['n_modes'], mode_index=settings_values['mode_number'],
                                n_eff_guess=settings_values['n_eff_guess'], group_index=settings_values['group_index'],
                                eigen_solver=ctx.solvers(physics_spec.name)['eigen'],
                                order=DISCRETIZATION_ORDERS[settings_values['discretization']],
                                dispersion_step=_dispersion_step(settings_values))
    else:
        solver = ModePhysics(ctx.domain, boundary_config=ctx.domain.boundary_config,
                             wavelength=first_solved_wavelength(ctx, settings_values), n_modes=settings_values['n_modes'],
                             mode_index=settings_values['mode_number'], n_eff_guess=settings_values['n_eff_guess'],
                             bend_radius=settings_values['bend_radius'],
                             bend_reference_x=settings_values['bend_reference_x'],
                             group_index=settings_values['group_index'],
                             eigen_solver=ctx.solvers(physics_spec.name)['eigen'],
                             bend_model=settings_values['bend_model'],
                             shifted_solver=ctx.solvers(physics_spec.name).get('shifted'),
                             dispersion_step=_dispersion_step(settings_values))
    solver.solves_in_step = ctx.study_type in SOLVED_ONCE_STUDIES
    write_dispersive_materials(ctx, physics_spec, solver, MODE_PERMITTIVITY_ARRAYS)
    follow_wavelength_setting(ctx, physics_spec, settings_values, solver)
    solver.set_follow_mode(settings_values['follow_mode'])
    return solver


def _dispersion_step(settings_values):
    """The dispersion stencil's relative step, None without the dispersion setting."""
    return float(settings_values['dispersion_step']) if settings_values['dispersion'] else None


def _stencil_steps(settings_values) -> int:
    """Frequency steps per solve beyond the main one: the dispersion stencil's, else group_index's two, else 0."""
    if settings_values['dispersion']:
        return len(DISPERSION_STEP_MULTIPLES)
    return 2 if settings_values['group_index'] else 0


def _in_plane_em_issues(vctx, path):
    """Error when another EM type shares the model: its xy plane is a propagation plane, not a cross-section; a
    thermal_noise study accepts em_fdfd_ez / _hz as the cross-section illumination (k_z = 0)."""
    allowed = _CROSS_SECTION_ILLUMINATION_TYPES if vctx.study_type == THERMAL_NOISE_STUDY else ()
    others = other_em_physics_labels(vctx, _TYPE_NAME, allowed)
    if not others:
        return []
    return [Issue('error', path, f"em_modes treats the xy plane as a waveguide cross-section (propagation along z), "
                                 f"while {', '.join(others)} propagate in the xy plane; they cannot share one model: "
                                 f"compute the modes in a separate model (the in-plane mode ports solve their own "
                                 f"slab modes; a thermal_noise study accepts em_fdfd_ez / em_fdfd_hz as an "
                                 f"illumination of the cross-section)")]


def _bend_issues(vctx, settings_values, path):
    """Bend: no periodic x axis, scale factor > 0 over the meshed grid, a warning without cpml on the outer side."""
    radius = settings_values['bend_radius']
    if radius == 0.0:
        return []
    if settings_values['bc_x_lo'] == 'periodic':
        return [Issue('error', path, 'bend_radius needs a non-periodic x axis (the bend map is not periodic in x); '
                                     'set bc_x_lo / bc_x_hi to cpml or a wall')]
    issues = []
    size = vctx.domain_size
    if mesh_kind(vctx) == TENSOR_MESH and size is not None:   # triangles: refused by _triangle_issues
        message = bend_factor_message(vctx.mesh.x_edges, radius,
                                      bend_reference(settings_values['bend_reference_x'], size[0]))
        if message is not None:
            issues.append(Issue('error', path, message))
    outer_face = 'x_hi' if radius > 0.0 else 'x_lo'
    if settings_values[f'bc_{outer_face}'] != 'cpml':
        issues.append(Issue('warning', path, f"bend_radius {radius:.4g} m radiates toward {outer_face}, which is "
                                             f"{settings_values[f'bc_{outer_face}']}, not cpml: the radiation is "
                                             f"reflected back, so Im n_eff / loss_db_per_cm miss the bend loss"))
    return issues


def _bloch_issues(vctx, physics_spec, settings_values, path):
    """Bloch k on a non-periodic axis (warning, ignored); with k != 0 errors for shg_overlap features and the
    thermal_noise / optomechanics studies (both refuse it at run time too)."""
    issues = fdfd_bloch_issues(vctx, physics_spec, settings_values)
    if not bloch_active_axes(settings_values):
        return issues
    for feature in physics_spec.features:
        if feature.enabled and feature.type == 'shg_overlap':
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                'shg_overlap needs Bloch k = 0: its 2 omega modes would need the Bloch wave vector '
                                '2 k; set bloch_kx / bloch_ky to 0'))
    if vctx.study_type in (THERMAL_NOISE_STUDY, *OPTOMECHANICAL_STUDIES):
        issues.append(Issue('error', path, f'a {vctx.study_type} study needs the em_modes modes at Bloch k = 0 (its '
                                           'overlaps assume no phase step across the period); set bloch_kx / bloch_ky '
                                           'to 0'))
    return issues


def _solver_issues(vctx, physics_spec, settings_values, path):
    """scipy missing: error; mode_number above n_modes: error; a mixed eigen factorization (MIXED_FACTORIZATIONS) on a
    tensor mesh: error; a line_block shifted node with two periodic axes: error; else (also under line_block with a
    shg_overlap / bend_overlap feature) the host SuperLU size limit (size_issue_for; other factorizations have
    none)."""
    issues = []
    factorization = eigen_factorization(vctx.solvers(physics_spec))
    if factorization in MIXED_FACTORIZATIONS and mesh_kind(vctx) == TENSOR_MESH:
        eigen_node = vctx.solvers(physics_spec)['eigen'].node   # named: profiler --compare then keeps the role
        named = f"eigen solver '{eigen_node}': " if eigen_node else ''
        issues.append(Issue('error', path, f'{named}the eigen factorization {factorization} needs the complex '
                                           'symmetric pencil of a triangles mesh (its loose complex64 solves are '
                                           'polished by Rayleigh quotients); the Yee cross-section operator is not '
                                           'complex symmetric: use '
                                           f"'{factorization.removesuffix('_mixed')}' (double) or a triangles mesh"))
    issues.extend(scipy_issues('em_modes', 'host sparse eigensolver', path))
    if settings_values['mode_number'] > settings_values['n_modes']:
        issues.append(Issue('error', path, f"mode_number {settings_values['mode_number']} exceeds n_modes "
                                           f"{settings_values['n_modes']}; raise n_modes or lower mode_number"))
    shifted = (vctx.solvers(physics_spec) or {}).get('shifted')
    prefix = ''
    if shifted is not None and shifted.solver_type.name == 'line_block':   # its own size rule: the memory estimate
        if settings_values['bc_x_lo'] == 'periodic' and settings_values['bc_y_lo'] == 'periodic':
            issues.append(Issue('error', path, LINE_BLOCK_BOTH_PERIODIC_TEXT))
        detached = sorted({feature.type for feature in physics_spec.features
                           if feature.enabled and feature.type in _DETACHED_FEATURES})
        if not detached:
            return issues
        prefix = f"the {' / '.join(detached)} solves use the eigen solver's own factor, not the line block: "
    if mesh_kind(vctx) == TENSOR_MESH:   # triangles: _triangle_issues
        nx, ny = int(vctx.mesh.nx), int(vctx.mesh.ny)
        issues += [Issue(issue.level, path, prefix + issue.message) for issue in superlu_size_issues(
            vctx, physics_spec, size_issue_for(nx, ny), 2 * nx * ny, path, role='eigen', symmetric=False)]
    return issues


def _triangle_issues(vctx, physics_spec, settings_values, path):
    """On a triangles mesh: errors for periodic faces, a bend and the thermal_noise / optomechanics studies (their
    overlaps read the tensor Yee points); the FEM size rule of host SuperLU on the estimated unknowns."""
    if mesh_kind(vctx) != TRIANGLE_MESH:
        return []
    issues = []
    if 'periodic' in (settings_values['bc_x_lo'], settings_values['bc_y_lo']):
        issues.append(Issue('error', path, f'em_modes on a triangles mesh: {PERIODIC_TEXT}'))
    if settings_values['bend_radius'] != 0.0:
        issues.append(Issue('error', path, 'bend_radius is not available on a triangles mesh yet; use a tensor mesh '
                                           'for bent guides'))
    if vctx.study_type in (THERMAL_NOISE_STUDY, *OPTOMECHANICAL_STUDIES):
        issues.append(Issue('error', path, f'a {vctx.study_type} study needs em_modes on a tensor mesh (its overlaps '
                                           'read the Yee cross-section fields)'))
    return issues + fem_size_issues(vctx, physics_spec, settings_values, path)


def _gyration_issues(vctx, settings_values, path):
    """A selected material setting gyration_x / gyration_y: errors for a mirror face normal to the other transverse
    axis (its image reverses that magnetisation), a bend and a triangles mesh."""
    issues = []
    set_names = [name for name in GYRATION_ARRAYS[MODE_POLARIZATION] if selected_material_sets(vctx, (name,))]
    for name, axis in (('gyration_x', 'y'), ('gyration_y', 'x')):
        faces = [face for face in (f'{axis}_lo', f'{axis}_hi')
                 if name in set_names and settings_values[f'bc_{face}'] in MIRROR_SIGNS]
        if faces:
            issues.append(Issue('error', path, f"a material sets {name} while {' / '.join(faces)} is a mirror face: "
                                               f'the mirror image of a magnetisation along {name[-1]} is reversed, so '
                                               'the mirrored guide is not the drawn one; model that side whole'))
    if set_names and settings_values['bend_radius'] != 0.0:
        issues.append(Issue('error', path, f"{' / '.join(set_names)}: the non-reciprocal phase shift is computed for "
                                           'straight guides only; set bend_radius to 0'))
    if set_names and mesh_kind(vctx) == TRIANGLE_MESH:
        issues.append(Issue('error', path, f"{' / '.join(set_names)}: the non-reciprocal phase shift is computed on "
                                           'tensor meshes only; use a tensor mesh'))
    return issues


def _scalar_outputs(settings_values, physics_spec):
    """n_eff_1 .. n_eff_<n_modes>, delta_beta_1 .. delta_beta_<n_modes> (ModePhysics.scalars)."""
    numbers = range(1, int(settings_values['n_modes']) + 1)
    return tuple(f'n_eff_{number}' for number in numbers) + tuple(f'delta_beta_{number}' for number in numbers)


_SCALAR_OUTPUTS_HELP = (
    'n_eff_<k>, k = 1 .. n_modes (unit 1): Re n_eff of mode k of the last solve, ranked as mode_table '
    '(frequency_domain: the last wavelength); a mode not found gives NaN plus a run-log warning. Example derived '
    'value {"name": "n_eff_te0", "expression": "modes_n_eff_1"} (operation mean of a constant = the value); per '
    'sweep value in a parameter sweep. delta_beta_<k> (1/m): beta_forward - beta_backward of mode k from '
    'gyration_x / gyration_y (0 without them; NaN for an evanescent mode); L_pi = pi / |delta_beta_<k>|.')

_SHARED_VALIDATE = make_validate_physics(MODE_PERMITTIVITY_SLOTS, time_domain=False,
                                         solved_wavelengths=_mesh_wavelengths)


def _validate_physics(vctx, physics_spec, settings_values):
    """The shared EM checks (periodic pairing, materials, slot writers, resolution and skin depth at every solved
    wavelength), the unused wavelength setting, other EM types, the bend, the solver, the Bloch settings, the
    triangles-mesh rules and the gyration rules."""
    path = ('physics', physics_spec.name)
    issues = _SHARED_VALIDATE(vctx, physics_spec, settings_values)
    issues.extend(unused_wavelength_issues(vctx, settings_values, path))
    issues.extend(_in_plane_em_issues(vctx, path))
    issues.extend(_bend_issues(vctx, settings_values, path))
    issues.extend(_solver_issues(vctx, physics_spec, settings_values, path))
    issues.extend(_bloch_issues(vctx, physics_spec, settings_values, path))
    issues.extend(_triangle_issues(vctx, physics_spec, settings_values, path))
    issues.extend(_gyration_issues(vctx, settings_values, path))
    issues.extend(_follow_issues(vctx, settings_values, path))
    issues.extend(solved_once_issues(vctx, physics_spec, path))
    return issues


def _follow_issues(vctx, settings_values, path):
    """Errors of follow_mode: a number never computed, runs whose order says nothing about how little a field changes."""
    number, study = settings_values['follow_mode'], vctx.spec.study
    if not number:
        return []
    texts = []
    if number > settings_values['n_modes']:
        texts.append(f"follow_mode {number} is above n_modes ({settings_values['n_modes']}): compute more modes")
    if isinstance(study.settings, dict) and study.settings.get('parity_sectors'):
        texts.append('follow_mode does not go with parity_sectors: each sector has other modes. Set the mirror faces of '
                     'one sector instead')
    if study.parameter_study is not None:
        texts.append('follow_mode needs a parameter sweep: the sets of a parameter study have no order in which a field '
                     'changes little')
    return [Issue('error', path, text) for text in texts]


# run-time estimate: host bytes moved per stored operator entry by one cross-section assembly (scipy curl products, PML
# stretch, active-set slicing, the shifted operator; calibrate against the assembly_seconds of the solve infos)
MODE_ASSEMBLY_BYTES_PER_ENTRY = 800
# (SuperLU factor, solve) of the [h_x; h_y] operator on the scalar 2D curve priced at n = 2 x cells, by its entries per row
# (memory_estimates.cross_section_row_entries): 9 = coupled, b = 2 unknowns per grid point make nested-dissection flops
# b^3 (n / b)^1.5 = b^1.5 n^1.5 and fill ~ b n log n (theory, as definition_bor's b = 3); 5 = two scalar grids of n / 2
MODE_LU_SCALES = {9: (2.0 ** 1.5, 2.0), 5: (2.0 ** -0.5, 1.0)}
_TURNING_SHARE = 0.01   # change of d around a ring (share of its largest entry) that is warned of with ring_crystal local
_DETACHED_FEATURES = ('shg_overlap', 'bend_overlap')   # each: one more SuperLU eigen-solve per mode solve
# ... of a triangles mesh: host bytes per stored entry of one fem_modes assembly (quadrature-point coefficients, six
# blocks, restriction, the shifted operator) and Python calls; uncalibrated (compare the solve infos' assembly_seconds)
FEM_MODE_ASSEMBLY_BYTES_PER_ENTRY = 2000
FEM_MODE_ASSEMBLY_CALLS = 400


def _detached_solves(settings_values, context) -> float:
    """Eigen-solves per mode solve of the shg_overlap (_shg_solve_counts) and bend_overlap features."""
    others = sum(1 for feature in context.physics_spec.features
                 if feature.enabled and feature.type in _DETACHED_FEATURES and feature.type != 'shg_overlap')
    return float(others + sum(_shg_solve_counts(settings_values, context)))


def _time_estimate(settings_values, mesh, context):
    """Per mode solve (one, or one per frequency_domain wavelength) the cross-section assemblies and shift-invert
    eigen-solves of the 'eigen' role (cross_section_modes.mode_eigen_count wide 2 n_modes + 10, an upper figure:
    lossless solves ask fewer; a real operator priced as real ARPACK, E1): the main one, one per shg_overlap /
    bend_overlap, with group_index 2 n_modes targeted searches (or two full ones: group_targeted), with dispersion 4
    n_modes (or four full ones); host SuperLU or the cuDSS factor of the role; a line_block 'shifted' node factors the
    main operators and serves all applications (full stencil searches; the detached ones on the eigen factor:
    factorised, applications priced alike); triangle meshes: _triangle_time_estimate."""
    if mesh.kind == TRIANGLE_MESH:
        return _triangle_time_estimate(settings_values, mesh, context)
    unknowns = 2.0 * int(mesh.n_cells)   # walls and mirrors remove some: an upper figure
    row_entries = cross_section_row_entries(context, settings_values['bend_radius'] != 0.0)
    nnz = row_entries * unknowns
    points = float(context.count('harmonic_points', 1)) if context.study.type == FREQUENCY_DOMAIN_STUDY else 1.0
    steps = _stencil_steps(settings_values)   # group index omega (1 +- step), dispersion omega (1 + s h)
    main = 1.0 + steps
    detached = _detached_solves(settings_values, context)
    # the assembly forms all 9 entries per row before it drops the vanishing h_x - h_y ones
    assembly = (te.HostStream(MODE_ASSEMBLY_BYTES_PER_ENTRY * 9 * unknowns), te.PythonCalls(200))
    solves = te.TimeEstimate((te.TimeItem(MODE_ASSEMBLY_ITEM, 'solve', points, 'exact',
                                          tuple((main + detached, op) for op in assembly),
                                          counter=physics_counter(context, 'solves')),))
    eigenpairs = max(mode_eigen_count(int(settings_values['n_modes']), int(unknowns)), 1)   # wide: an upper figure
    default_basis = mode_default_basis(eigenpairs, cpml_cross_section(settings_values))
    lu_scale, solve_scale = MODE_LU_SCALES[row_entries]   # host factors; a cuDSS one is priced from nnz
    common = dict(unknowns=unknowns, nnz=nnz, value_bytes=16, solves=points * (main + detached),
                  eigenpairs=eigenpairs, factor_scale=lu_scale, solve_scale=solve_scale,
                  default_basis=default_basis, symmetric=False)
    # the line_block path prices its own product_ops
    shifted = context.solvers.get('shifted')
    if shifted is None or shifted.solver_type.name != 'line_block':
        # E1: a real operator's own host factor is float64 and host ARPACK runs real (one real solve per application,
        # float64 basis: value_bytes 8 prices exactly that route); a cuDSS factor (device matvec) or the device
        # Krylov-Schur around the host solve (gpu run, large basis) stay complex
        from ...model.definition_helpers import eigen_subspace_size
        from ...solvers.arpack_shift_invert import APPLICATIONS_PER_BASIS_GUESS, arnoldi_basis_size, device_arnoldi_fits
        from ...solvers.wanted_pairs import JUDGED_APPLICATIONS_PER_BASIS
        from .memory_estimates import real_cross_section_solve
        subspace_size = eigen_subspace_size(context.solvers)
        basis = arnoldi_basis_size(eigenpairs, int(unknowns), subspace_size, default_basis)
        judged = cpml_cross_section(settings_values) and judged_mode_search(
            int(unknowns), eigenpairs, eigen_factorization(context.solvers) in CUDSS_FACTORIZATIONS, subspace_size)
        per_basis = JUDGED_APPLICATIONS_PER_BASIS if judged else APPLICATIONS_PER_BASIS_GUESS
        if judged:   # the host Krylov-Schur, also on a gpu runtime
            common['run_backend'] = 'cpu'
        device_krylov = context.backend == 'gpu' and device_arnoldi_fits(unknowns, basis, host_matvec=True)
        if (eigen_factorization(context.solvers) not in CUDSS_FACTORIZATIONS and not device_krylov
                and real_cross_section_solve(settings_values, context)):
            common['value_bytes'] = 8
        # group index / dispersion (mode_step_betas): per step one targeted search per mode (an upper figure: close
        # modes share a shift), each its own factorisation + GROUP_TARGETED_APPLICATIONS, when group_targeted against
        # the main solve's priced count; else one full search per step as the main one
        full_searches, targeted_searches = 1.0 + detached, 0.0
        if steps:
            n_shifts = int(settings_values['n_modes'])
            if group_targeted(n_shifts, per_basis * basis):
                targeted_searches = float(steps * n_shifts)
            else:
                full_searches += float(steps)
        searches = full_searches + targeted_searches
        applications = (full_searches * per_basis * basis
                        + targeted_searches * GROUP_TARGETED_APPLICATIONS)
        host_work = dict(common, solves=points * searches, applications_per_basis=applications / (searches * basis))
        return te.combine((solves, context.solver_work('eigen', factorizations=points * searches,
                                                       **eigen_backend_kwargs(context), **host_work)))
    nx, ny = int(mesh.nx), int(mesh.ny)
    periodic = (settings_values['bc_x_lo'] == 'periodic', settings_values['bc_y_lo'] == 'periodic')
    axis = 1 if all(periodic) else line_block_axis(nx, ny, *periodic)   # both periodic: refused by validation
    block = 2 * (nx if axis == 0 else ny)
    parts = [solves, kept_line_block_factors(context, unknowns, nnz, points * main, block),
             context.solver_work('eigen', factorizations=0.0, product_ops=factor_solve_ops(
                 unknowns, block, nnz, shifted.values.get('precision', 'mixed')), **common)]
    if detached:
        parts.append(te.TimeEstimate((te.TimeItem(DETACHED_FACTORISATIONS_ITEM, 'factorisation', points * detached,
                                                  'exact', (te.HostLU(unknowns, 2, True, scale=lu_scale),),
                                                  counter=role_counter(context, 'eigen', 'eigen_factorizations')),)))
    return te.combine(parts)


def _triangle_time_estimate(settings_values, mesh, context):
    """em_modes on a triangles mesh: per mode solve one FEM assembly (+ 2 with group_index: the perturbation pencils)
    and one eigen-solve (with dispersion + 4 full solves of len(modes) + 2 modes, each its assembly and factor; one per 2
    omega solve of shg_overlap) of the estimated unknowns (host SuperLU priced at FEM_LU_FILL_FACTOR x the 2D curve,
    uncalibrated; the arpack_shift_invert recipe leaves cuDSS in 2D unestimated); a polished mixed LDL^T prices its complex64 basis."""
    order = DISCRETIZATION_ORDERS[settings_values['discretization']]
    unknowns = float(estimated_unknowns(int(mesh.n_elements), int(mesh.n_edges), int(mesh.n_nodes), order))
    nnz = FEM_ENTRIES_PER_ROW[order] * unknowns
    points = float(context.count('harmonic_points', 1)) if context.study.type == FREQUENCY_DOMAIN_STUDY else 1.0
    # dispersion: a full solve per stencil frequency; group_index: the Hellmann-Feynman pencils at omega (1 +- step)
    stencil_solves = float(len(DISPERSION_STEP_MULTIPLES)) if settings_values['dispersion'] else 0.0
    detached = _detached_solves(settings_values, context)
    assemblies = 1.0 + detached + (stencil_solves if stencil_solves else 2.0 if settings_values['group_index'] else 0.0)
    extra_solves = stencil_solves + detached
    assembly = (te.HostStream(FEM_MODE_ASSEMBLY_BYTES_PER_ENTRY * nnz), te.PythonCalls(FEM_MODE_ASSEMBLY_CALLS))
    solves = te.TimeEstimate((te.TimeItem(FEM_MODE_ASSEMBLY_ITEM, 'solve', points, 'exact',
                                          tuple((assemblies, op) for op in assembly),
                                          counter=physics_counter(context, 'solves')),))
    from ...model.definition_helpers import eigen_subspace_size
    host = eigen_backend_kwargs(context)
    eigenpairs = mode_eigen_count(int(settings_values['n_modes']))
    polished = fem_modes_polished(eigen_factorization(context.solvers), unknowns)   # its complex64 device basis
    if cpml_cross_section(settings_values) and not polished and judged_mode_search(
            estimated_transverse_unknowns(int(mesh.n_elements), int(mesh.n_edges), order), eigenpairs,
            eigen_factorization(context.solvers) in CUDSS_FACTORIZATIONS, eigen_subspace_size(context.solvers)):
        from ...solvers.wanted_pairs import JUDGED_APPLICATIONS_PER_BASIS
        host = dict(host, run_backend='cpu', default_basis=pml_basis(eigenpairs),
                    applications_per_basis=JUDGED_APPLICATIONS_PER_BASIS)
    return te.combine((solves, context.solver_work('eigen', unknowns=unknowns, nnz=nnz, value_bytes=16,
                                                   solves=points * (1.0 + extra_solves),
                                                   factorizations=points * (1.0 + extra_solves),
                                                   eigenpairs=eigenpairs,
                                                   factor_scale=FEM_LU_FILL_FACTOR, solve_scale=FEM_LU_FILL_FACTOR,
                                                   single_basis=polished, **host)))


EM_MODES = PhysicsType(
    name=_TYPE_NAME,
    label='Electromagnetic Waves, cross-section modes',
    family=EM_FAMILY,
    group='em',
    spaces_2d=('cross_section',),
    default_instance_name='modes',
    description=_DESCRIPTION,
    summary='Guided modes of a waveguide whose cross-section is the drawn plane, light travelling out of the plane: '
            'effective index, loss, polarisation and field shape of each mode, optionally heated or bent.',
    settings=_SETTINGS,
    features=_FEATURES,
    material_properties=_MATERIAL_PROPERTIES + _GYRATION_PROPERTIES,
    unset_values=em_unset_values(_MATERIAL_PROPERTIES, MODE_PERMITTIVITY_SLOTS, converted=_converted_wavelengths),
    material_schema=EM_MATERIAL_SCHEMAS[MODE_POLARIZATION],
    optional_material_schema={name: (0.0, (name,)) for name in GYRATION_ARRAYS[MODE_POLARIZATION]},
    state_fields=tuple(ModeRenderer.field_infos[name]
                       for name in ('e_intensity', 'sz', *MODE_PERMITTIVITY_ARRAYS, 'sigma_e')),
    output_fields=tuple(ModeRenderer.field_infos.values()),
    source_slots=source_slot_docs(MODE_PERMITTIVITY_SLOTS),
    supported_studies=(MODE_ANALYSIS_STUDY, FREQUENCY_DOMAIN_STUDY, THERMAL_NOISE_STUDY, *OPTOMECHANICAL_STUDIES),
    solved_once_studies=SOLVED_ONCE_STUDIES,
    default_study={'type': MODE_ANALYSIS_STUDY},
    uses_dispersion=True,
    counts_undamped_poles=True,
    create=_create,
    domain_requirements=fdfd_domain_requirements,   # bloch faces where bloch_kx / bloch_ky != 0
    shortest_wavelength=_shortest_mesh_wavelength,
    validate=_validate_physics,
    memory_estimate=modes_memory_estimate,
    time_estimate=_time_estimate,
    scalar_outputs=_scalar_outputs,
    scalar_outputs_help=_SCALAR_OUTPUTS_HELP,
    # shifted: the shift-invert factors of the eigen-solve; Automatic sparse_direct = host SuperLU through the eigen
    # role (nothing of its own), line_block = batched device factors (ModePhysics class comment)
    # eigen MIXED_FACTORIZATIONS: the Rayleigh-polished complex64 LDL^T of the triangle pencil; refused on tensor meshes.
    # 'auto' -> cuDSS on a gpu tensor mesh: the mode loop is solve-bound (hundreds of applications per factor), the
    # single-thread host SuperLU solve was 6 - 24 ms per application at 4e4 - 1.6e5 unknowns (profile cuDSS 1 - 3x
    # faster from ~6e4), and the device matvec keeps the Krylov-Schur loop on the GPU (E4); triangles keep superlu
    solver_roles={'eigen': eigen_role(mixed_factorization=True, auto_factorizations={TENSOR_MESH: 'cudss'}),
                  'shifted': SolverRole('general', 'sparse_direct', precisions=('mixed', 'double'))},
    subpixel_smoothing=True,
    rereads_materials=True,
    conformal_boundaries=True,   # pec_domain cut cells (cross_section_modes pec_cuts; 2D Cartesian)
    backends=('gpu', 'cpu'),   # host eigen solve, mode fields on the Domain's xp
    grids=BOTH_GRIDS,         # triangles: solvers/modes_fem
)


def _selftest_cases():
    """The CPU cross-section then the model-run em_modes SelfTestCases (imported on the first registry.selftests())."""
    from .selftests_carriers import CARRIER_SELFTEST_CASES
    from .selftests_cross_section import CROSS_SECTION_CPU_SELFTESTS
    from .selftests_dispersive_index import DISPERSIVE_INDEX_SELFTEST_CASES
    from .selftests_em_modes import EM_MODES_SELFTEST_CASES
    from .selftests_modes_backend import MODES_BACKEND_SELFTEST_CASES
    from .selftests_modes_fem import MODES_FEM_SELFTEST_CASES
    from .selftests_shg_overlap import SHG_OVERLAP_SELFTEST_CASES
    from .selftests_waveguide_outputs import WAVEGUIDE_OUTPUT_SELFTEST_CASES
    return (*CROSS_SECTION_CPU_SELFTESTS, *EM_MODES_SELFTEST_CASES, *CARRIER_SELFTEST_CASES,
            *SHG_OVERLAP_SELFTEST_CASES, *MODES_BACKEND_SELFTEST_CASES, *MODES_FEM_SELFTEST_CASES,
            *WAVEGUIDE_OUTPUT_SELFTEST_CASES, *DISPERSIVE_INDEX_SELFTEST_CASES)


def register(registry):
    """Register em_modes (after the FDTD / FDFD types: their material Params stay first per name), its templates
    (incl. the pn phase shifters of selftests_carriers), then its selftest loader."""
    registry.register_physics(EM_MODES)
    registry.register_template(
        'strip_waveguide_modes', STRIP_WAVEGUIDE_MODES_LABEL, STRIP_WAVEGUIDE_MODES_DESCRIPTION,
        strip_waveguide_modes_spec,
        summary='Guided modes of a 500 by 220 nanometre silicon waveguide in glass at 1550 nm: effective index, '
                'polarisation and field shape of the first four modes.')
    registry.register_template(
        'thermo_optic_phase_shifter', THERMO_OPTIC_PHASE_SHIFTER_LABEL, THERMO_OPTIC_PHASE_SHIFTER_DESCRIPTION,
        thermo_optic_phase_shifter_spec,
        summary='A gold heater warms a silicon waveguide in glass; the effective index of the guided mode rises with '
                'the heater power. Steady heat, then the modes, for three heater powers.')
    registry.register_template(
        'pn_phase_shifter_depletion', PN_PRESCRIBED_LABEL, PN_PRESCRIBED_DESCRIPTION, pn_phase_shifter_depletion_spec,
        summary='A silicon rib waveguide with a junction of p- and n-doped silicon at its centre. Reverse bias widens '
                'the carrier-free zone, which raises the effective index slightly and lowers the loss. The carriers '
                'follow a textbook formula, for three bias voltages.')
    registry.register_template(
        'pn_phase_shifter_electrostatics', PN_ELECTROSTATICS_LABEL, PN_ELECTROSTATICS_DESCRIPTION,
        pn_phase_shifter_electrostatics_spec,
        summary='The doped silicon rib waveguide of the prescribed-carrier phase shifter, but the electric potential '
                'between the two contacts is solved first and the carriers follow it. Three bias voltages.')
    for template in DEVICE_TEMPLATES:
        registry.register_template(*template)
    registry.register_selftests(_selftest_cases)
