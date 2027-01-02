"""Model-layer definition of the 'membrane' physics type (a tensioned film, optionally with
plate bending, on triangle meshes and in 1D models; settings, tension / areal density / loss / bending vocabulary,
clamps, supports, loads, probes, ports, mode projections, the resonance table, PML padding, Bloch cells, validation,
memory and run-time estimates) plus its selftest loader."""
import cmath
import math
from dataclasses import dataclass, replace

import numpy as np

from ...core import time_estimate as te
from ...core.constants import FACES, TENSOR_MESH, TRIANGLE_MESH
from ...core.harmonic_probe import harmonic_probe_result, phasor_series
from ...core.mirror import mirror_faces
from ...core.model_check import reported_elsewhere
from ...core.memory_estimate import (COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES, EIGEN_SOLVE_PHASE, FLOAT32_BYTES,
                                     FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES, INT32_BYTES, MemoryEstimate,
                                     host_counted_lu_bytes,
                                     phase_before_items, solver_item, superlu_host_bytes, window_cell_count)
from ...core.solve_method import HeldObject, MethodStep, SolveMethod
from ...fem.diffusion import FEM_FILL_FACTOR, lagrange_entries_per_dof, painted_fraction
from ...fem.harmonic_resonances import PML_RESONANCE_FRACTION, resonance_table
from ...fem.mesher import window_inset
from ...fem.pml import DEFAULT_PML_REFLECTION
from ...fem.squeeze_film import GAS_TABLE_COLUMNS, GAS_TABLE_UNITS, gas_damping_totals
from ...model.definition_gas_film import (SQUEEZE_FILM_GAS_STATE_PARAMS, film_gas_issues, film_gas_state,
                                          plain_values)
from ...model.definition_helpers import (DIFFUSION_DIRECT_BACK_ENDS, DISCRETIZATION_SETTING,
                                         KEPT_SOLUTION_BYTES_PER_DOF, bloch_memory_settings, cudss_external,
                                         eigen_factorization, eigen_role, eigen_search, eigen_search_counts,
                                         eigen_search_rows,
                                         element_order, evaluates_to, harmonic_frequency_items, held_face_issues,
                                         host_direct_back_end, kept_resonance_count, linear_host_direct_at,
                                         material_part, merged_materials, on_triangles,
                                         optional_material_param, possible_material_names, reduced_sweep_memory_items,
                                         reports_model_checks, resolved_back_end, reused_sweep,
                                         plain_number, scalar_harmonic_build_items, selected_material_data,
                                         shown_field_items,
                                         static_state_kept, study_frequencies, superlu_sized, validate_points_inside)
from ...model.definition_periodic import (lattice_images, periodic_shift_issues, periodic_shift_of,
                                          periodic_shift_param)
from ...model.expressions import ExpressionError
from ...model.geometry import expand_entities
from ...model.schema import (EIGENFREQUENCY_STUDY, ELECTROSTATIC_PULL_IN_STUDY, FREQUENCY_RESPONSE_STUDY, NONLINEAR_VIBRATION_STUDY,
                             TIME_DEPENDENT_STUDY, DomainRequirements, FeatureType, Issue, Param, PhysicsType, SolverRole,
                             UnsetValue, feature_path, refusal_issue, resolve_values, solver_backend)
from ...solvers.arpack_shift_invert import (APPLICATIONS_ITEM, CUDSS_FACTORIZATIONS, DEVICE_PENCIL_MIN_ENTRIES,
                                            FACTORISATIONS_ITEM, MIXED_EIGEN_MIN_UNKNOWNS, arnoldi_basis_bytes,
                                            arnoldi_basis_size)
from ...solvers.device_matrices import device_matrix_bytes, device_product_bytes
from ...solvers.direct_estimates import (mesh_factor_entries, operator_copy_bytes, size_factor_entries,
                                         solve_buffer_bytes, solve_peak_bytes)
from ...solvers.host_direct import (HOST_DIRECT_BACK_ENDS, double_of, factor_label, host_direct_precision,
                                    host_library_remedy, solver_host_bytes, superlu_bytes_scale)
from ...solvers.direct_estimates import SPLU_LIMIT_UNKNOWNS, SPLU_WARN_UNKNOWNS, device_pencil_bytes
from ...solvers.solve_steps import STIFFNESS_MASS_PENCIL, frequency_sweep_steps, shift_invert_steps
from ...solvers.sparse_direct import CUDSS_BACK_ENDS, scipy_available
from .materials import (ALPHA_ARRAY, BENDING_ARRAY, BENDING_LOSS_ARRAY, BETA_ARRAY, COUPLED_TENSION_SLOTS, FILM_BENDING_ARRAY,
                        LOSS_ARRAY, MEMBRANE_PROPERTY_ARRAYS, MEMBRANE_SCHEMA,
                        OPTIONAL_MEMBRANE_SCHEMA, POISSON_ARRAY, REMOVED_MATERIAL_PROPERTIES, SHEET_MODULUS_ARRAY,
                        STRETCHING_LOSS_ARRAY, WIDTH_ARRAY)
from .definition_electrode import (ELECTRODE_FEATURES, pull_in_issues, rest_features, rest_shape_time,
                                   starts_from_rest_shape)
from .definition_sparameters import SPARAMETERS_FEATURE, sparameter_host_items, sparameter_modes
from .definition_steady_states import (PORT_EFFECTS, PROBE_EFFECTS, STEADY_STATES_FEATURE, steady_state_issues, steady_state_memory,
                                       steady_state_work)
from .definition_transient import (STRETCHING_FACTOR, STRETCHING_OPERATORS, TIME_FUNCTION_PARAM, TRANSIENT_FEATURES,
                                   TRANSIENT_PARAMS, membrane_dynamics, steps_in_time, stretching_operator_bytes,
                                   time_domain, time_function, transient_issues, transient_memory,
                                   transient_time)
from .beam_spot import BEAM_SPOT_COLUMNS, SPOT_RESOLUTION_ELEMENTS, BeamSpotCoupling, beam_spot_host_bytes
from .bending_fem import CHUNK_ITEMS, EDGE_DEGREE, PLATE_PENALTY
from .bending_check import judge_bytes
from .bending_loss import LAYER_REFUSE, LAYER_WARN, LOW_TENSION_SHARE, SHIFT_WARN, SLACK_LOSS_REFUSE
from .resonance_rows import CLAMP_FORCE, CLAMP_Q, TOTAL_Q, clamp_columns, extent_columns
from .ports import HELD_PORT_ADVICE, HELD_PORT_CONSEQUENCE, PORT_UNIFORM_RTOL, port_result, unfolded_modes
from .renderer import MEMBRANE_FIELD_INFOS, STATE_FIELD_NAMES, shown_label
from .solver_common import DISCRETIZATIONS, ResonanceTableMonitor
from .transient import MEMBRANE_SCALARS
from .squeeze_film import BLOCH_FILM_CONSEQUENCE, MEMBRANE_VENT_CHOICES

MEMBRANE_TYPE_NAME = 'membrane'   # = selftests._MEMBRANE_TYPE (selftests never import this)
_GRIDS = (TENSOR_MESH, TRIANGLE_MESH)   # tensor = 1D models only (validation refuses a 2D tensor mesh)
DEFAULT_PML_CELLS = 8
_PML_FACE_SETTINGS = tuple(f'pml_{face}' for face in FACES)
# 'linear' role (the driven solve of a frequency_response study): sparse_direct, the cuDSS back ends (gpu backend,
# triangle meshes: LDL^T of the complex symmetric operator, refactorised per frequency on the kept plan); back_end
# 'auto' = cudss_mixed there on the gpu backend with nvmath-python, PARDISO on large cpu models, else host SuperLU;
# cusolver_qr refused (the membrane factorises host matrices only); MUMPS / PARDISO factorise the host A(omega) on
# triangles (LDL^T, analysis reused per frequency); a 1D model keeps the host SuperLU factor (validation refuses cuDSS /
# MUMPS / PARDISO nodes there; 'auto' stays SuperLU on a line)
_DRIVEN_STUDIES = (FREQUENCY_RESPONSE_STUDY, NONLINEAR_VIBRATION_STUDY)   # one harmonic: the same pencil and factor
MEMBRANE_LINEAR_ROLE = SolverRole('general', 'sparse_direct', studies=(*_DRIVEN_STUDIES, TIME_DEPENDENT_STUDY),
                                  precisions=('double',), setting_choices={'back_end': DIFFUSION_DIRECT_BACK_ENDS},
                                  auto_back_ends={TRIANGLE_MESH: 'cudss_mixed'})


# ---- settings ----
_DISCRETIZATION_PARAM = Param(
    DISCRETIZATION_SETTING, 'choice', 'quadratic', label='Discretization', choices=tuple(DISCRETIZATIONS),
    choice_labels=(('quadratic', 'Quadratic elements'), ('linear', 'Linear elements')),
    help='Lagrange order of w on the triangles of a 2D model (P2 isoparametric on circle / ellipse edges) and on the '
         'cells of a 1D model. Resonance errors fall as (k h)^4 for P2, (k h)^2 for P1 (k = 2 pi f / c, c = sqrt(T / '
         'rho_s)).',
    tip='How the displacement varies inside each element: quadratic is far more accurate per element, linear is '
        'cheaper.')
_TARGET_FREQUENCY_PARAM = Param(
    'target_frequency', 'float', 0.0, label='Eigenfrequency target', unit='Hz', min=0.0,
    help='Eigenfrequency study only: the resonances nearest it (shift-invert about (2 pi target_frequency)^2, moved '
         '1e-4 above so a target on a resonance still factors); 0 = the lowest, which needs a clamp (a free membrane '
         'has a 0 Hz mode). With a PML and no pml_frequency it sets the PML strength, so it must then be > 0.',
    tip="Used only by an 'Eigenfrequency' study: the resonances closest to this frequency are found.\n\n"
        '0 finds the lowest ones.')
_AXIAL_WAVENUMBER_PARAM = Param(
    'axial_wavenumber', 'float', 0.0, label='Axial wavenumber', unit='rad/m',
    help='1D models only: w ~ W(x) exp(-j k_y y), the line the cross-section of a guide along y; adds T_yy (1 + j eta) '
         'k_y^2, so a strip of width W clamped at both ends has omega_n = c sqrt((n pi / W)^2 + k_y^2), c = sqrt(T / '
         'rho_s) (sweep a parameter for the dispersion; below the cut-off n pi c / W, k_y is imaginary). With a '
         'bending_stiffness D it adds D (1 + j eta) (W\'\'\'\' - 2 k_y^2 W\'\' + k_y^4 W). 0 = uniform along y (a '
         'string or strip). A 2D model refuses a nonzero value (use periodic_y with bloch_ky).',
    tip='Only in a 1D model: the wave number of a wave running along the strip; sweep it for the frequency versus '
        'wave number curve of a membrane waveguide.\n\n0 means a strip that does not vary along its length.')


def _pml_params():
    """pml_<face> per outer face, pml_cells, pml_reflection and pml_frequency (triangle meshes)."""
    faces = tuple(Param(
        f'pml_{face}', 'bool', False, label=f'PML on {face}',
        help=('Triangle meshes only: a perfectly matched layer beyond this face, a ring of pml_cells x the mesh dx '
              '(MeshSpec pml_layers element layers across), material continued from the window edge, stretch s = 1 - '
              'j beta (d / w)^2 (d the depth, w the thickness); beta from pml_reflection for the fastest wave of the '
              'ring at the reference frequency omega_r (see pml_frequency): c = sqrt(T / rho_s), with '
              'bending_stiffness D the propagating plate wave c^2 = (T + sqrt(T^2 + 4 D rho_s omega_r^2)) / (2 '
              'rho_s). Outer side clamped (w = 0; with bending also dw/dn = 0). With bending the ring must resolve '
              'sqrt(D / T) like the window and needs one element layer per cell (MeshSpec pml_layers empty or >= '
              'pml_cells, else strong reflection; validation warns). Absorbed waves give resonances frequency_imag > '
              '0 and a radiation Q; resonances with more than half their energy in the layer are dropped as PML modes. '
              'Waves far below omega_r are absorbed less. Keep clamps, line forces and probes off the face; every '
              'physics sharing the mesh must ring the same faces.'),
        tip=(f'Adds a perfectly matched layer (PML), an absorbing border, beyond {face}: waves leave as if the '
             'membrane continued forever there.\n\n'
             'Gives each resonance a radiation quality factor. Only on a triangle mesh.'))
        for face in FACES)
    cells = Param('pml_cells', 'int', DEFAULT_PML_CELLS, label='PML thickness (elements)', unit='1', min=1, max=100,
                  help='Ring thickness in mesh dx (h_max) on every pml_<face> face; a fair part of the longest '
                       'wavelength c / f there (6-12 typical).',
                  tip='How thick the absorbing layer is, in element sizes.\n\n8 is typical.')
    reflection = Param('pml_reflection', 'float', DEFAULT_PML_REFLECTION, label='PML reflection', unit='1', min=0.0,
                       min_exclusive=True, max=1.0,
                       help='Theoretical round-trip reflection R at normal incidence for the fastest speed c of the '
                            'ring at omega_r: beta = 3 ln(1 / R) c / (2 omega_r w); oblique and slower waves are '
                            'absorbed more in depth, less at grazing incidence. A very small R makes the profile '
                            'steep, which the discretisation reflects instead: 1e-4 to 1e-8 typical.',
                       tip='Share of a wave that comes back after crossing the absorbing layer and back; smaller '
                           'absorbs more, but too small makes the layer itself reflect.\n\n1e-6 is typical.')
    frequency = Param('pml_frequency', 'float', None, label='PML reference frequency', unit='Hz', min=0.0,
                      min_exclusive=True, optional=True,
                      help='omega_r / (2 pi), fixed for the study (the resonance pencil stays linear in omega^2). '
                           'Empty: target_frequency (eigenfrequency) or the first frequency solved (frequency_response: '
                           'put the lowest first for the strongest absorption over the sweep).',
                      tip='Frequency the absorbing layer is tuned for; empty uses the eigenfrequency target or the '
                          'first frequency of the sweep.')
    return faces + (cells, reflection, frequency)


_AXES = ('x', 'y')


def _periodic_params():
    """periodic_x / _y and bloch_kx / _ky (Bloch cells on periodic triangle meshes, eigenfrequency)."""
    periodic = tuple(Param(
        f'periodic_{axis}', 'bool', False, label=f'Periodic {axis}',
        help=('Triangle mesh, eigenfrequency study only: the lo / hi faces of this axis are one Bloch pair, w(hi) = '
              'w(lo) exp(-j bloch_k L) (L the window size along the axis); the mesher matches their nodes (no PML '
              'ring there). The modes of the reduced pencil P^H K P, P^H M P (complex Hermitian; real when every k L '
              'is a multiple of pi) are complex (w_re / w_im / w_abs). With bending the seam slope jump is penalised '
              'like any interior edge. Clamps, supports, line forces and ports stay off periodic faces; with every '
              'bloch_k 0 a cell without a clamp has a 0 Hz mode: set target_frequency > 0.'),
        tip=(f'Makes the {axis} faces periodic: the model is one cell of an infinite periodic membrane (a patterned '
             'or perforated film, a strip of an infinite guide).\n\nOnly for an eigenfrequency study on a '
             'triangle mesh.')) for axis in _AXES)
    bloch = tuple(Param(
        f'bloch_k{axis}', 'float', 0.0, label=f'Bloch wave vector {axis}', unit='rad/m', follows_parameters=True,
        visible_if=((f'periodic_{axis}', (True,)),),
        help=(f'Used only with periodic_{axis}: phase step exp(-j k L) per period L; k and k + 2 pi / L are the same '
              'state; 0 = plain periodic. Swept by a parameter, one eigenfrequency study per k gives the band diagram '
              '(a strip clamped on two faces and periodic along the third: the guide dispersion f_n(k)). Typical: pi / '
              'L at the zone edge. A sweep with reuse_build follows it: only the phases change, the assembly and a '
              'coupled tension are kept.'),
        tip=('Wave number along this axis: each period vibrates with a phase lag of this value times the period '
             'length.\n\n0: all periods vibrate alike. Swept up to pi over the period, it gives the frequency bands.'))
        for axis in _AXES)
    return (*periodic, *bloch, periodic_shift_param())


_BEFORE_RELEASE_PARAM = Param(
    'tension_before_release', 'bool', False, label='Tension before release',
    help='1D models with ribbon_width only: the tension of the materials is that of the film on its substrate, sigma_0 h '
         '(equal along x and y; 1.14 GPa x 20 nm = 22.8 N/m), and the ribbon is then released: free to contract across its '
         'width, held along x at its ends. Its force is the same along the whole length, F = int (T_xx - nu T_yy) / (E h) '
         'dx / int dx / (E h b), with E h = sheet_youngs_modulus and nu = plate_poisson_ratio (both needed) and b the '
         'width; a ribbon of one width keeps sigma_0 (1 - nu). Off: the tension of each part is that of the released '
         'ribbon. 2D: solve the release with solid_mechanics and the coupling solid_membrane_tension.',
    tip='Only for ribbons in a 1D model: enter the tension the film had on its substrate, and the tension left after '
        'etching it free is worked out from the widths.\n\nOff: the tension entered is that of the finished ribbon.')

_SETTINGS = (_DISCRETIZATION_PARAM, _TARGET_FREQUENCY_PARAM, _AXIAL_WAVENUMBER_PARAM, *_pml_params(),
             *_periodic_params(), *TRANSIENT_PARAMS, _BEFORE_RELEASE_PARAM)


def _pml_faces(settings_values) -> tuple:
    """Outer faces whose pml_<face> setting is on."""
    return tuple(face for face in FACES if settings_values and settings_values.get(f'pml_{face}'))


def _periodic_axes(settings_values) -> tuple:
    """Axes ('x', 'y') whose periodic_<axis> setting is on."""
    return tuple(axis for axis in _AXES if settings_values and settings_values.get(f'periodic_{axis}'))


def _bloch_wavenumber(settings_values, axis) -> float:
    value = (settings_values or {}).get(f'bloch_k{axis}', 0.0)
    return float(value) if isinstance(value, (int, float)) else 0.0


@dataclass(frozen=True)
class MembranePadding:
    """DomainRequirements.boundary_config of the membrane PML: npml_sides = ring thickness in mesh dx per face."""
    npml_sides: dict

    def differences(self, other) -> tuple:
        """Names that differ from another config ('type' for another class)."""
        if not isinstance(other, MembranePadding):
            return ('type',)
        return ('npml_sides',) if dict(self.npml_sides) != dict(other.npml_sides) else ()


def _domain_requirements(settings_values):
    """The PML ring (pml_cells x dx on the pml_<face> faces) and the periodic axes (matching side nodes) of a triangle
    mesh."""
    faces = _pml_faces(settings_values)
    padding = None
    if faces:
        cells = int(settings_values.get('pml_cells') or DEFAULT_PML_CELLS)
        padding = MembranePadding({face: cells if face in faces else 0 for face in FACES})
    return DomainRequirements(boundary_config=padding, periodic_axes=_periodic_axes(settings_values),
                              periodic_shift=periodic_shift_of(settings_values))


# ---- material vocabulary ----
def _material_property(name, label, unit, minimum, help_text, tip, soft_consequence=''):
    """Optional material Param; with a soft_consequence `minimum` is its soft_min (core.model_check overrides it)."""
    param = optional_material_param(name, label, unit, MEMBRANE_PROPERTY_ARRAYS[name],
                                    None if soft_consequence else minimum, help_text, tip)
    return replace(param, soft_min=minimum, soft_consequence=soft_consequence) if soft_consequence else param


_ACTIVE_FILM_CONSEQUENCE = (
    'a negative damping feeds energy into the film: its resonances have a negative Q (growing), driven amplitudes are '
    'those of a steady state that a real film would not settle in once the gain outweighs the losses, and a '
    'time_dependent run then grows exponentially')


_TENSION_HELP = (
    'Isotropic film tension = film stress x thickness (e.g. 1 GPa x 50 nm silicon nitride = 50 N/m); the coupled '
    'tension slots add to it. Wave speed c = sqrt(T / areal_density). An element with no tension and no areal_density '
    'is a hole (not solved, its outline a free edge). Compressive (negative) values give no restoring force: '
    'modes that buckle (negative stiffness, with or without loss) and those with Re omega <= 0 are dropped. A film '
    'without bending_stiffness that is compressed on more than a tenth of its area has no valid modes and is refused (less: a warning); a plate gets a '
    'warning where the compressed area is wider than pi sqrt(D / |T|). A tension that varies in space (an expression of '
    'x and y, a coupled stress) is read at the element centres and solved as a second-order polynomial per element '
    'through the values of the neighbours of the same material; it jumps at material borders only (draw a step as an '
    'object with its own material). PML ring: one value per element. Bloch cell: a tension that does not continue across '
    'the periodic sides gives a warning; the solid of a coupled tension must be periodic there too. Free edge: '
    'nothing pulls across it in a real film, so a typed tension that does gives a warning (any face or outline with a '
    'feature counts as held): a film with free sides or holes takes its tension from solid_mechanics, a ribbon along '
    'x only tension_xx, (1 - nu) x film stress x thickness.')
_MATERIAL_PROPERTIES = (
    _material_property('tension', 'Tension', 'N/m', None, _TENSION_HELP,
                       'Pulling force per width of the film: film stress times thickness.\n\n'
                       'Typical: 50 N/m for 50 nm of silicon nitride at 1 GPa.'),
    _material_property('tension_xx', 'Tension xx', 'N/m', None,
                       'N_xx; overrides tension along x (an anisotropic or coupled prestress).',
                       "Tension along x; replaces 'Tension' there."),
    _material_property('tension_yy', 'Tension yy', 'N/m', None,
                       'N_yy; overrides tension along y. 1D models: the tension along the guide, read only by the '
                       'axial_wavenumber term.',
                       "Tension along y; replaces 'Tension' there."),
    _material_property('tension_xy', 'Tension xy', 'N/m', None,
                       'Shear N_xy (unset = 0, array allocated only when set); [[N_xx, N_xy], [N_xy, N_yy]] should be '
                       'positive definite. Ignored in 1D models.',
                       'Shear part of the tension; empty means none.'),
    _material_property('areal_density', 'Areal density', 'kg/m^2', 0.0,
                       'rho_s = rho h (e.g. 3100 kg/m^3 x 50 nm silicon nitride = 1.55e-4). Unset = 0: with no '
                       'tension either the element is a hole.',
                       'Mass per area of the film: density times thickness.\n\n'
                       'Typical: 1.55e-4 kg/m^2 for 50 nm of silicon nitride.'),
    _material_property('loss_factor', 'Loss factor', '1', 0.0,
                       'Loss of the film as a whole, 1 / Q as measured on it: T (and D of a plate) becomes T (1 + j eta), '
                       'so Q = 1 / eta (exactly Re s / (2 Im s), s = sqrt(1 + j eta)). Unset = 0 (array allocated only '
                       'when set). Typical 1e-6 to 1e-3. Not the loss factor of the material: a tensioned film loses '
                       'only what its bending loses, far less than its material alone would. Enter that one as '
                       'bending_loss_factor; both set: the two losses add.',
                       'Loss of the film as a whole: 1 over the quality factor measured on it.\n\n'
                       'The loss of the material itself goes into the bending loss factor. Empty means no loss.',
                       _ACTIVE_FILM_CONSEQUENCE),
    _material_property('rayleigh_alpha', 'Mass damping (alpha)', '1/s', 0.0,
                       'Viscous mass-proportional damping: adds j omega alpha rho_s w (C = alpha M), a modal Q = omega '
                       '/ alpha (low modes damped most, e.g. gas drag). Unset = 0. Variable in space (per material); '
                       'in every study (the eigenfrequency study then solves the damped quadratic problem, the '
                       'time_dependent study integrates it).',
                       'Damping proportional to the mass: the quality factor of a resonance is about 2 pi f / alpha.'
                       '\n\nEmpty means none.', _ACTIVE_FILM_CONSEQUENCE),
    _material_property('rayleigh_beta', 'Stiffness damping (beta)', 's', 0.0,
                       'Viscous stiffness-proportional damping: adds j omega beta (the tension and bending terms of '
                       'K) w (C = beta K), a modal Q = 1 / (omega beta) (high modes damped most). Unset = 0. Variable '
                       'in space (per material); in every study. Unlike loss_factor it is a real time-domain '
                       'damping (loss_factor is refused in the time_dependent study).',
                       'Damping proportional to the stiffness: the quality factor of a resonance is about 1 / (2 pi '
                       'f beta).\n\nEmpty means none.', _ACTIVE_FILM_CONSEQUENCE),
    _material_property('sheet_youngs_modulus', 'Young modulus x thickness', 'N/m', 0.0,
                       'E h of the geometric nonlinearity (tension from stretching, von Karman membrane), with '
                       'plate_poisson_ratio (set both): 250 GPa x 50 nm = 12.5 kN/m. The deflection stretches the film by '
                       '1/2 grad w x grad w, the in-plane displacement relaxes at once (div N = 0, plane stress) and the '
                       'tension rises by N(x, y). Unset = 0: linear. Set it on the whole film, guides and frames too: '
                       'film without it that joins film with it is an error (it would act as a free edge), and the '
                       'length of guide drawn does not matter. In-plane edges: held where w is held (clamped, simply '
                       'supported, clamped lines), at port cuts and on the outer side of an absorbing ring (the guide '
                       'goes on there); symmetry and antisymmetry hold the normal component only; other edges and hole '
                       'outlines are free of traction. A 1D model is a strip that is uniform along y (no strain along y: C '
                       '= E h / (1 - nu^2) per 1 m of width; a narrow string that may contract: nu = 0): N is constant '
                       'along each piece between its held ends, a varying C enters as the series average 1 / mean(1 / C), '
                       'a piece with a free end or hole gains no tension. eigenfrequency: the resonance_table adds '
                       'modal_mass, duffing_k3 = 4 U4 (U4 the stretching energy of the mode at 1 m peak; a complex mode '
                       'of a film with ports or losses: 32 / 3 of its average over one period) and '
                       'amplitude_frequency_coefficient kappa = 3 k3 / (8 k): f(a) = f0 (1 + kappa a^2) at peak '
                       'amplitude a (Duffing backbone, hardening; the first term only), and warns where the film is stretched '
                       'too fast to slide along itself at once (twice f not far below its in-plane resonances; the '
                       'film of an absorbing ring left out). time_dependent: the full force '
                       'enters every step. nonlinear_vibration: every steady state under one drive. frequency_response '
                       'stays linear.',
                       'In-plane stiffness of the film that makes large vibrations stiffen (tension rises with '
                       'stretching): Young modulus times thickness.\n\nSet it on the whole film together with the Poisson '
                       'ratio. Empty keeps the vibration linear.'),
    _material_property('bending_stiffness', 'Bending stiffness', 'N m', 0.0,
                       'D = E h^3 / (12 (1 - nu^2)) (e.g. 250 GPa, 80 nm, nu 0.23: 1.13e-11 N m), adding D (1 + j '
                       'eta) del^4 w (a tensioned Kirchhoff plate). Set in any material (0 included), it switches the '
                       'whole physics to plate elements: Hermite cubic lines in 1D, on triangles the C0 interior '
                       'penalty form (discretization quadratic; a PML stretches it too; ports and mode projections take '
                       'numeric plate strip modes). Then clamped also holds dw/dn = 0, simply_supported and '
                       'antisymmetry hold w only, symmetry the slope only. The clamped boundary layer sqrt(D / T) (0.38 '
                       'um for the example at 80 N/m) must be resolved near clamps; even unresolved it moves a clamped '
                       'wall inward by sqrt(D / T), so a tiny D is no film limit there (D = 1e-12 N m at 80 N/m '
                       'lowered the transmission through a 44 um barrier near cut-off by 17 %). The choice for every 2D '
                       'film that is not pulled in all directions: ribbons, strings, trampolines, sharp corners.',
                       'Bending stiffness of the film: Young modulus times thickness cubed over 12 (1 - Poisson ratio '
                       'squared).\n\nSet it for ribbons and for every film with slack places. Empty means a membrane '
                       'without bending.'),
    _material_property('plate_poisson_ratio', 'Plate Poisson ratio', '1', None,
                       'nu of the bending moments M = D [(1 - nu) H(w) + nu tr H(w) I] (triangles; unset = 0): it '
                       'changes only free and simply supported plate edges; D already holds its 1 / (1 - nu^2). 1D '
                       'models ignore it there (exact for clamped and simply supported ends). Also nu of the stretching film: '
                       'sheet_youngs_modulus needs it set (1D models too); it turns no plate on. Must lie in (-1, 0.5].',
                       'Poisson ratio of the film: used when large vibrations stretch it, and in the bending moments of a '
                       'plate (there it only matters at free edges).'),
    _material_property('bending_loss_factor', 'Bending loss factor', '1', 0.0,
                       'Loss factor eta_b of the material itself (what a stress-free piece would show), acting on the '
                       'bending term alone; the tension stores energy without loss, so Q is far above 1 / eta_b '
                       '(dissipation dilution). A clamped square of side L, mode (1, 1): 1 / Q = eta_b (2 l + 2 pi^2 '
                       'l^2), l = sqrt(D / T) / L: Q = 38 / eta_b for 50 nm silicon nitride at 1 GPa and L = 20 um, 2100 '
                       '/ eta_b at 1 mm. Which loss to enter: a Q measured on the film: loss_factor = 1 / Q; a loss '
                       'factor of the material: this one. Both set: they add. It needs one bending stiffness in the same '
                       'material. Which one: bending_stiffness is right for every film; film_bending_stiffness saves the fine '
                       'mesh at the clamps where the film is pulled in every direction (held all round, also with round '
                       'holes) and in 1D models, never for a 2D ribbon. '
                       'film_bending_stiffness: the film stays a film, and the loss comes from closed forms: '
                       '(eta_b / 2) sqrt(D T_nn) |dw/dn|^2 per length of clamped edge, where the film bends within '
                       'sqrt(D / T_nn) (nearly all of the loss), the like at supported lines, line forces and borders '
                       'where the tension jumps, and eta_b D times the curvature inside; no extra mesh is needed. '
                       'Error of the loss: a fraction of about 2 l on the square (2 % at 20 um), in general of the '
                       'order of sqrt(D / T) over the wavelength / 2 pi or over the radius of a curved edge. Where '
                       'the tension varies, it is the local T that counts: along the free edge of a relaxed hole '
                       'T_nn is 0 and the film rule loses its base. Q of cells with round, oval and unevenly '
                       'stressed holes (50 nm, 1 GPa, cell 100 um) was 3 to 5 % below that of the plate, 10 % for '
                       'thin ligaments, far more where a straight edge leaves the film nearly slack: above '
                       f'{100.0 * LOW_TENSION_SHARE:.0f} % of the loss in such film a warning names the place; a resonance that '
                       f'loses more than {100.0 * SLACK_LOSS_REFUSE:.0f} % where the film is slack, compressed or held by its '
                       'bending more than by its tension is an error (use the plate). '
                       'Elements far smaller than sqrt(D / T) make Q of a film too high (warning). '
                       'bending_stiffness: a plate, D (1 + j (eta + eta_b)) from the solved field; its mesh must '
                       'resolve the clamped edges: first elements higher than '
                       f'{LAYER_WARN:g} sqrt(D / T_nn) give a warning, higher than {LAYER_REFUSE:g} an error. In '
                       'every study but time_dependent (hysteretic loss: refused). Every solution is checked for curvature that is '
                       'not resolved (warning with the element size needed) or that a uniform tilt already causes, as a '
                       'tension that is not in equilibrium on the mesh does (warning; an error when it dominates). Left out: loss in a PML ring and '
                       'outside a film port, the kink under a point force (1D: under every inner force); at large amplitude '
                       'the resting tension sets the edge layer, and the loss of the stretching itself is '
                       'stretching_loss_factor.',
                       'Loss factor of the material itself. It acts only where the film bends, so the quality factor of '
                       'a tensioned film is much higher than 1 over it.\n\nNeeds a bending stiffness: of a film or of a '
                       'plate. Empty means none.', _ACTIVE_FILM_CONSEQUENCE),
    _material_property('film_bending_stiffness', 'Bending stiffness of a film (loss only)', 'N m', 0.0,
                       'D = E h^3 / (12 (1 - nu^2)) (250 GPa, 50 nm, nu 0.23: 2.75e-12 N m) of a film that is solved '
                       'without bending: read by bending_loss_factor alone, it changes no frequency and turns no plate '
                       'on. For 1D models and for 2D films pulled in every direction, held all round or periodic, with '
                       'round holes at most: no fine mesh at the clamps is needed, which pays where the film is '
                       'hundreds of sqrt(D / T) wide. The frequencies miss the bending: too low by about 2 sqrt(D / T) / '
                       'L between clamps L apart (50 nm, 1 GPa: 0.5 % at 100 um); an eigenfrequency study estimates that '
                       f'from the modes and warns above {100.0 * SHIFT_WARN:g} % (also without this property, where the material '
                       'sets youngs_modulus with the Poisson ratio and its thickness follows from a coupled solid, from '
                       'sheet_youngs_modulus or from areal_density / rho). Not for a 2D ribbon, string or '
                       'trampoline with free sides, whether its tension is typed or comes from a solid: nothing pulls it '
                       'across, so without bending it is a set of strings side by side, whose modes mix at will (a ribbon '
                       '200 um x 4 um: Q 8e4 and 15 among the modes near the true one, where the plate has 3.7e6); such '
                       'resonances are refused: set bending_stiffness, or use a 1D model with ribbon_width. One tension '
                       'typed for both directions hides this: it pulls across the free sides, which no released ribbon '
                       'feels (frequencies 1 / sqrt(1 - nu) too high, no twisting modes among the low ones; the run '
                       'warns). '
                       'Needs discretization quadratic, and tension across every clamped edge (without one there is '
                       'no thin edge layer: an error). A tension that varies is followed inside the elements; where it is '
                       'close to 0 the film rule fails (see bending_loss_factor). Not together with bending_stiffness '
                       'anywhere in the model.',
                       'Bending stiffness that sets how much of the material loss the film feels: Young modulus times '
                       'thickness cubed over 12 (1 - Poisson ratio squared).\n\nIt changes nothing but the loss. Only for '
                       'films held all round and for 1D models; a ribbon drawn in 2D needs the other bending stiffness.'),
    _material_property('ribbon_width', 'Ribbon width', 'm', 0.0,
                       '1D models only: width b of a ribbon or string cut from the film, a number per material or an '
                       'expression of x (a taper; one value per cell, its centre). Every other property stays that of the film '
                       '(tension T = stress x thickness, areal_density, stiffnesses); b multiplies them all, and the loads '
                       '(pressure, forces per m of width), so that energies, modal_mass and duffing_k3 are those of the ribbon '
                       'itself, no longer per m of width. A uniform b changes no frequency, Q or motion. The force b T must '
                       'be the same along the ribbon (1 % is allowed, its mean is used; more is an error): give the part '
                       'twice as wide half the tension, or let tension_before_release find it. The film may contract across '
                       'the ribbon: the stretching takes E h, not E h / (1 - nu^2), and the bending stiffness of a ribbon '
                       'narrow against its waves is E h^3 / 12 (only the edge layer at a clamp keeps the 1 / (1 - nu^2)). '
                       'Set it on the whole film. Good for '
                       'ribbons long against their width and gentle changes of width: at a step the edge of the wide part '
                       'beside the narrow one is slack in truth, which a 1D model does not hold: the loss is '
                       'higher (a 3 : 1 step within 2 um of a 1 to 3 um wide ribbon: Q 10 % lower, a sharp one 3 x).',
                       'Width of a ribbon or string in a 1D model; it may change along the length.\n\nEmpty: a film that is '
                       'uniform across, with results per metre of width.'),
    _material_property('stretching_loss_factor', 'Stretching loss factor', '1', 0.0,
                       'Loss factor eta_s of sheet_youngs_modulus, E h (1 + j eta_s), for the stretching at twice the frequency '
                       'of a large vibration: the steady part of the tension rise loses nothing. Q then falls with the '
                       'amplitude a: 1 / Q = 1 / Q_0 + amplitude_loss_coefficient a^2, a column the resonance_table adds (first '
                       'order in eta_s, relaxed film of any shape and several materials; one eta_s everywhere and a mode '
                       'without loss of its own: (2 / 3) eta_s amplitude_frequency_coefficient). nonlinear_vibration holds the '
                       'same loss in every state. It is the loss of the material under even stretch, no other property '
                       'stands in for it: where the whole thickness loses alike it equals bending_loss_factor, where thin '
                       'surface layers lose it is a third of that (bending strains the surfaces three times as much, '
                       'by the energy). Unset = 0. Refused in time_dependent (hysteretic).',
                       'Loss of the film material when a large vibration stretches it, which lowers the quality factor as the '
                       'amplitude grows.\n\nNeeds the sheet Young modulus. Empty means none.', _ACTIVE_FILM_CONSEQUENCE),
)

_SLOT_DOCS = {
    'coupled_tension_xx': ('N/m', 'Coupled tension N_xx per element (1D: per cell), e.g. the relaxed prestress h '
                                  'sigma_xx of a solid; added to tension_xx, replaced by each transfer. The film is '
                                  'solved with a smooth tension through these values inside each material.'),
    'coupled_tension_yy': ('N/m', 'Coupled tension N_yy, as coupled_tension_xx.'),
    'coupled_tension_xy': ('N/m', 'Coupled shear tension N_xy, as coupled_tension_xx (ignored in 1D models).'),
    'coupled_pressure': ('Pa', 'Force per area along +z per element from couplings (currents_sheet_lorentz_force), '
                               'added to the pressure features (0 in a PML ring), replaced by each transfer. '
                               'frequency_response: the real amplitude at phase 0 of every frequency; time_dependent: '
                               'the value until the next transfer; no part of the eigenfrequency study.'),
}


# ---- feature callbacks ----
def _apply_clamped(ctx, solver, feature_spec, values, selection):
    for face in selection.outer_faces:
        solver.clamp_face(face)
    if selection.objects:
        if ctx.domain.grid_kind != TRIANGLE_MESH:
            raise ValueError(f"clamped '{feature_spec.name}': a 1D membrane is clamped at its ends x_lo / x_hi only")
        solver.clamp_edges(ctx.boundary_edges(selection.objects))
    if values.get('mobility') is not None:   # clamped_line has none
        places = [(name, {'face': name}) for name in selection.outer_faces]
        places += [(name, {'edges': ctx.boundary_edges([name])}) for name in selection.objects]
        for name, place in places:
            solver.add_clamp_mobility(feature_spec.name if len(places) == 1 else f'{feature_spec.name}_{name}',
                                      lambda frequency: values['mobility'].evaluate({**ctx.parameters, 'f': frequency}),
                                      **place)
    return None


def _apply_simply_supported(ctx, solver, feature_spec, values, selection, odd_mirror=False):
    """simply_supported and antisymmetry (odd_mirror: w = 0, slope free)."""
    for face in selection.outer_faces:
        solver.support_face(face)
    if selection.objects:
        if ctx.domain.grid_kind != TRIANGLE_MESH:
            raise ValueError(f"{feature_spec.type} '{feature_spec.name}': a 1D membrane is held at its ends x_lo / "
                             'x_hi only')
        solver.support_edges(ctx.boundary_edges(selection.objects), odd_mirror=odd_mirror)
    return None


def _apply_antisymmetry(ctx, solver, feature_spec, values, selection):
    """The odd mirror: the simply_supported hold, along which a stretched film may slide; its faces are mirror planes
    and vent a squeeze film (odd pressure)."""
    _apply_simply_supported(ctx, solver, feature_spec, values, selection, odd_mirror=True)
    solver.mark_odd_mirror_faces(selection.outer_faces)
    return None


def _apply_squeeze_film(ctx, solver, feature_spec, values, selection):
    """squeeze_film.MembraneSqueezeFilm on the selected domains, registered with the triangle solver (evaluated per
    resonance after each eigen solve)."""
    if ctx.domain.grid_kind != TRIANGLE_MESH:
        raise ValueError(f"squeeze_film_damping '{feature_spec.name}': triangle meshes only")
    from .squeeze_film import MembraneSqueezeFilm
    film = MembraneSqueezeFilm(feature_spec.name, ctx.domain_mask(selection.entities), values['gap'],
                               values['viscosity'], slip=values['slip'], vents=values['vents'],
                               **film_gas_state(values))
    film.model_check = reported_elsewhere()   # _validate_squeeze_film judged a Bloch cell
    return solver.add_squeeze_film(film)


def _squeeze_film_result(session, solver, film, feature_spec, options):
    return film.table()


def _apply_symmetry(ctx, solver, feature_spec, values, selection):
    """The even mirror: nothing on a film (its free edge), the slope dw/dn = 0 alone on a plate."""
    for face in selection.outer_faces:
        solver.symmetry_face(face)
    if selection.objects:
        if ctx.domain.grid_kind != TRIANGLE_MESH:
            raise ValueError(f"symmetry '{feature_spec.name}': a 1D membrane has mirror planes at its ends x_lo / x_hi "
                             'only')
        solver.symmetry_edges(ctx.boundary_edges(selection.objects))
    return None


def _apply_port(ctx, solver, feature_spec, values, selection):
    faces = list(selection.outer_faces)
    if ctx.domain.grid_kind != TRIANGLE_MESH or len(faces) != 1 or selection.objects:
        raise ValueError(f"port '{feature_spec.name}': one outer face of a triangle mesh")
    return solver.add_port(feature_spec.name, faces[0], values['mode_count'], values['incident_mode'],
                           values['amplitude'], values['phase'], values['tension_tolerance'],
                           incidents=_port_incidents(values), sector_drive=bool(values['sector_drive']),
                           section=_port_section(feature_spec.name, values))


def _port_section(name, values):
    """(section_start, section_end) [m] of a port, None for the whole face (both empty); ValueError for one end."""
    start, end = values.get('section_start'), values.get('section_end')
    if start is None and end is None:
        return None
    if start is None or end is None:
        raise ValueError(f"port '{name}': give both section_start and section_end (or neither: the whole face)")
    return float(start), float(end)


def _port_incidents(values):
    """[(unfolded mode, amplitude [m], phase [deg])] of incident_modes (amplitude / phase lists or the single
    values), None without the list (incident_mode then)."""
    modes = values.get('incident_modes') or []
    if not modes:
        return None
    amplitudes = values.get('incident_amplitudes') or [values['amplitude']] * len(modes)
    phases = values.get('incident_phases') or [values['phase']] * len(modes)
    if len(amplitudes) != len(modes) or len(phases) != len(modes):
        raise ValueError(f'port: incident_amplitudes / incident_phases need one entry per incident mode '
                         f'({len(modes)})')
    return [(int(round(mode)), float(amplitude), float(phase)) for mode, amplitude, phase in zip(modes, amplitudes,
                                                                                                  phases)]


def _port_feature_result(session, solver, name, feature_spec, options):
    """port_result plus the extras tension_spread / tension_tolerance / medium_warning / free_walls and the
    mirror-sector extras mirror_walls / sector_modes / sector_signs / sector_drive_scale (solver.port_medium)."""
    result = port_result(*solver.port_records(name))
    result.update(solver.port_medium(name))
    return result


@dataclass(frozen=True, eq=False)
class ModeProjectionMonitor:
    """Runtime of a mode_projection feature: guide axis (0 x / 1 y), cross-section [m], counts, the located sample
    points (ports.ModeProjector), the per-frequency record (ports.ProjectionRecord), result axis and averaged points."""
    name: str
    guide_axis: int
    cross_start: float
    cross_end: float
    mode_count: int
    projector: object
    record: object
    result_axis: str = 'position'      # 'position' | 'frequency' (window mean of |a_n|^2 per recorded frequency)
    averaged_points: object = None     # bool (points,): positions inside the averaging window


def _averaged_points(name, positions, values) -> np.ndarray:
    """Bool mask of the sample positions inside [average_start, average_end] (empty ends: the projection range)."""
    tolerance = 1e-9 * max(abs(float(positions[-1]) - float(positions[0])), 1e-300)
    low = float(positions[0]) if values['average_start'] is None else float(values['average_start'])
    high = float(positions[-1]) if values['average_end'] is None else float(values['average_end'])
    inside = (positions >= low - tolerance) & (positions <= high + tolerance)
    if not inside.any():
        raise ValueError(f"mode_projection '{name}': no sampled position lies in the averaging window [{low:g}, "
                         f'{high:g}] m (positions {float(positions[0]):g} .. {float(positions[-1]):g} m)')
    return inside


def _apply_mode_projection(ctx, solver, feature_spec, values, selection):
    if ctx.domain.grid_kind != TRIANGLE_MESH:
        raise ValueError(f"mode_projection '{feature_spec.name}': triangle meshes only")
    x0, y0, x1, y1 = ctx.domain.mesh.window
    axis = _AXES.index(values['guide_axis'])
    along, cross = ((x0, x1), (y0, y1)) if axis == 0 else ((y0, y1), (x0, x1))
    inset = window_inset(ctx.domain.mesh.window)   # sample points on the window edge stay inside the mesh

    def chosen(name, default):
        return float(default) if values[name] is None else float(values[name])
    cross_start, cross_end = chosen('cross_start', cross[0]), chosen('cross_end', cross[1])
    positions = np.linspace(chosen('start', along[0] + inset), chosen('end', along[1] - inset), int(values['points']))
    projector, record = solver.add_mode_projection(feature_spec.name, axis, cross_start, cross_end, positions,
                                                   int(values['mode_count']))
    return ModeProjectionMonitor(feature_spec.name, axis, cross_start, cross_end, int(values['mode_count']), projector,
                                 record, values['result_axis'],
                                 _averaged_points(feature_spec.name, positions, values)
                                 if values['result_axis'] == 'frequency' else None)


def _projection_series(projection) -> tuple:
    """({mode_<n>_re / _im / _abs / _phase: real array}, units) of complex projections (mode_count, ...) [m]."""
    series, units = {}, {}
    for number, values in enumerate(projection, start=1):
        phasor_series(f'mode_{number}', values, 'm', series, units)
    return series, units


def _projection_power_result(monitor, feature_spec) -> dict:
    """result_axis 'frequency': per recorded frequency the mean of |a_n|^2 over the averaged positions [m^2]."""
    if not len(monitor.record):
        raise ValueError(f"mode_projection '{feature_spec.name}': result_axis 'frequency' needs a frequency_response "
                         'run (no frequency recorded yet)')
    frequencies, projections = monitor.record.recorded()   # (n_frequencies, mode_count, points)
    mode_power = np.mean(np.abs(projections[:, :, monitor.averaged_points]) ** 2, axis=2)   # (n_frequencies, modes)
    series, units = {}, {}
    for number in range(1, mode_power.shape[1] + 1):
        power = np.ascontiguousarray(mode_power[:, number - 1])
        series[f'mode_{number}_power'], units[f'mode_{number}_power'] = power, 'm^2'
        series[f'mode_{number}_rms'], units[f'mode_{number}_rms'] = np.sqrt(power), 'm'
    series['total_power'], units['total_power'] = np.ascontiguousarray(mode_power.sum(axis=1)), 'm^2'
    averaged = monitor.projector.positions[monitor.averaged_points]
    window = projections[:, :, monitor.averaged_points]   # complex (n_frequencies, modes, averaged points)
    averaged_series = {f'mode_{number}_{part}': np.ascontiguousarray(getattr(window[:, number - 1, :], attribute))
                       for number in range(1, window.shape[1] + 1)
                       for part, attribute in (('re', 'real'), ('im', 'imag'))}
    return {'kind': 'xy', 'x': frequencies, 'x_label': 'Frequency', 'x_unit': 'Hz',
            'y_label': 'window mean of |a_n|^2', 'series': series, 'series_units': units,
            'cross_section': [monitor.cross_start, monitor.cross_end], 'guide_axis': _AXES[monitor.guide_axis],
            'average_window': [float(averaged[0]), float(averaged[-1])], 'average_points': int(averaged.size),
            'averaged_series': averaged_series, **_projection_sector_extras(monitor)}


def _projection_sector_extras(monitor) -> dict:
    """Wall and mirror-sector extras of a mode projection: free_walls (None on a plate), plate_walls (strip wall kinds
    of a plate projection, else None), mirror_walls and its modes on the unfolded guide (sector_modes / sector_signs,
    ports.unfolded_modes; core.mirror.combine_sector_modes; None on a plate: numbered on the drawn guide)."""
    projector = monitor.projector
    if projector.plate:
        return {'free_walls': None, 'plate_walls': list(projector.plate_walls or ()),
                'mirror_walls': list(projector.mirror_walls), 'sector_modes': None, 'sector_signs': None}
    numbers, signs = unfolded_modes(projector.mirror_walls, monitor.mode_count)
    return {'free_walls': list(projector.free_walls), 'plate_walls': None,
            'mirror_walls': list(projector.mirror_walls), 'sector_modes': numbers.tolist(),
            'sector_signs': signs.tolist()}


def _mode_projection_result(session, solver, monitor, feature_spec, options):
    """The shown solution's a_n(p) vs position; after a frequency response also frequencies [Hz] and
    frequency_series {mode_<n>_<part>: (n_frequencies, points)}. result_axis 'frequency': _projection_power_result."""
    if monitor.result_axis == 'frequency':
        return _projection_power_result(monitor, feature_spec)
    if solver.selected_resonance is None and solver.response_frequency is None:
        raise ValueError(f"mode_projection '{feature_spec.name}': not solved yet (run an eigenfrequency or "
                         'frequency_response study)')
    series, units = _projection_series(solver.shown_mode_projection(feature_spec.name))
    axis_name = _AXES[monitor.guide_axis]
    result = {'kind': 'xy', 'x': monitor.projector.positions.copy(), 'x_label': f'Position {axis_name}', 'x_unit': 'm',
              'y_label': f'mode amplitudes a_n ({shown_label(solver)})', 'series': series, 'series_units': units,
              'cross_section': [monitor.cross_start, monitor.cross_end], 'guide_axis': axis_name,
              **_projection_sector_extras(monitor)}
    if solver.selected_resonance is None and len(monitor.record):   # a driven run: every recorded frequency
        frequencies, projections = monitor.record.recorded()
        result['frequencies'] = frequencies
        result['frequency_series'] = _projection_series(np.moveaxis(projections, 1, 0))[0]
    return result


def _apply_pressure(ctx, solver, feature_spec, values, selection):
    mask = ctx.domain_mask(selection.entities)
    solver.add_pressure(mask, ctx.eval_field(values['pressure'], mask), values['phase'],
                        time_function=time_function(ctx, values['time_function']))
    return None


def _apply_line_force(ctx, solver, feature_spec, values, selection):
    force = complex(values['force']) * _rotation(values['phase'])
    function = time_function(ctx, values['time_function'])
    for face in selection.outer_faces:
        solver.add_face_force(face, force, time_function=function)
    if selection.objects:
        if ctx.domain.grid_kind != TRIANGLE_MESH:
            raise ValueError(f"line_force '{feature_spec.name}': a 1D membrane takes end forces on x_lo / x_hi only")
        solver.add_edge_force(ctx.boundary_edges(selection.objects), force, time_function=function)
    return None


def _apply_line_force_line(ctx, solver, feature_spec, values, selection):
    """A force per length along interior line objects (the mesh edges of the line: both elements share it)."""
    if ctx.domain.grid_kind != TRIANGLE_MESH:
        raise ValueError(f"line_force_line '{feature_spec.name}': line objects need a 2D model on a triangle mesh")
    edges = ctx.boundary_edges(selection.objects)
    if not len(edges):
        raise ValueError(f"line_force_line '{feature_spec.name}': its line objects hold no mesh edge (are they "
                         'embedded in the mesh?)')
    solver.add_edge_force(edges, complex(values['force']) * _rotation(values['phase']),
                          time_function=time_function(ctx, values['time_function']))
    return None


def _apply_point_force(ctx, solver, feature_spec, values, selection):
    function = time_function(ctx, values['time_function'])
    for name in selection.objects:
        solver.add_point_force(ctx.point(name), values['force'], values['phase'], time_function=function)
    return None


def _apply_probe(ctx, solver, feature_spec, values, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"field_probe '{feature_spec.name}' needs exactly one point object, got "
                         f'{len(selection.objects)}')
    name = selection.objects[0]
    if ctx.domain.grid_kind == TRIANGLE_MESH:
        return solver.add_probe_node(feature_spec.name, ctx.point_node(name))
    return solver.add_probe_at(feature_spec.name, ctx.point(name)[0])


def _probe_result(session, solver, probe, feature_spec, options):
    """harmonic_probe_result + sector_rule 'linear' (parity sectors: the drawn point's phasor is the sector mean);
    time domain: w [m] vs t [s]."""
    series = solver.probe_series(probe)
    if series is not None:
        times, values = series
        return {'kind': 'xy', 'x': times, 'x_label': 't', 'x_unit': 's', 'y_label': 'w', 'series': {'w': values},
                'series_units': {'w': 'm'}}
    return {**harmonic_probe_result(probe.record), 'sector_rule': 'linear'}


DILUTION_COLUMN = 'dilution_factor'   # resonance_table column with a bending_loss_factor (dilution_factors)
LOSS_RATE_COLUMN = 'loss_rate_'   # + port name: resonance_table column [rad/s] of an eigen solve with ports
INTERNAL_LOSS = 'internal'        # the same for the loss inside the film (loss_factor, PML): no port may take the name
_DUFFING_COLUMNS = ('modal_mass', 'duffing_k3', 'amplitude_frequency_coefficient')
_DUFFING_UNITS = ('kg', 'N/m^3', '1/m^2')
AMPLITUDE_LOSS_COLUMN = 'amplitude_loss_coefficient'   # [1/m^2], after them with a stretching_loss_factor


def _apply_resonance_table(ctx, solver, feature_spec, values, selection):
    """ResonanceTableMonitor; with a selection the region (element mask) and min_region_fraction go to the solver."""
    if selection.entities:
        if selection.is_all:
            raise ValueError(f"resonance_table '{feature_spec.name}' selects 'all': select the domains of the region")
        solver.set_resonance_region(ctx.domain_mask(selection.entities), values['min_region_fraction'])
    elif values['min_region_fraction']:
        raise ValueError(f"resonance_table '{feature_spec.name}': min_region_fraction > 0 needs a domain selection")
    return ResonanceTableMonitor(feature_spec.name)


_MIN_REGION_FRACTION_PARAM = Param(
    'min_region_fraction', 'float', 0.0, label='Minimum region fraction', unit='1', min=0.0, max=1.0,
    help='Resonances whose region_energy_fraction lies below this are dropped (counted in the study log; the search '
         'widens as for PML modes). 0 keeps all; > 0 needs a domain selection. Typical 0.5: keep the modes of a drum, '
         'drop those of its frame or of an attached strip.',
    tip='Keeps only the resonances with at least this share of their energy inside the selected domains.\n\nNeeds a '
        'selection; 0 keeps every resonance and only lists the share.')


def _apply_domain_energy(ctx, solver, feature_spec, values, selection):
    """The element masks of the selected domains, one per entity (read by _domain_energy_result)."""
    if selection.is_all:
        return [('all', ctx.domain_mask(selection.entities))]
    return [(name, ctx.domain_mask([name])) for name in selection.entities]


def _domain_energy_result(session, solver, masks, feature_spec, options):
    """Table: per selected domain kinetic_energy, strain_energy, total_energy [J] and its share of the whole
    membrane's total (of the shown resonance / response: cycle averages; time domain: the current state)."""
    energies = solver.domain_energies([mask for _, mask in masks])
    whole = solver.scalars()
    total = whole.get('kinetic_energy', math.nan) + whole.get('strain_energy', math.nan)
    rows = []
    for (name, _), energy in zip(masks, energies):
        domain_total = energy['kinetic_energy'] + energy['strain_energy']
        rows.append([name, energy['kinetic_energy'], energy['strain_energy'], domain_total,
                     domain_total / total if total > 0.0 else math.nan])
    return {'kind': 'table', 'columns': ['domain', 'kinetic_energy', 'strain_energy', 'total_energy', 'energy_share'],
            'units': ['', 'J', 'J', 'J', '1'], 'rows': rows, 'total_energy': total,
            'time': getattr(solver, 'transient_time', None)}


def _loss_rate_columns(solve) -> tuple:
    """(names, rows [rad/s]) of the loss_rate_* columns of an eigen solve with ports (port_resonances.port_loss_rates),
    ((), ()) without ports."""
    record = solve.info.get('port_loss_rates')
    if record is None:
        return (), ()
    return tuple(f'{LOSS_RATE_COLUMN}{name}' for name in (*record['ports'], INTERNAL_LOSS)), record['rates']


def _resonance_table_result(session, solver, monitor, feature_spec, options):
    """fem resonance_table plus the GAS_TABLE_COLUMNS totals of the evaluated squeeze films (triangles) and, with ports,
    the loss rate through each port and inside the film (_loss_rate_columns); with a bending loss DILUTION_COLUMN,
    with a loss of the stretching AMPLITUDE_LOSS_COLUMN; clamp loss and extent of the modes (resonance_rows)."""
    if solver.eigen_solve is None:
        raise ValueError(f"resonance_table '{feature_spec.name}': not solved yet (run an eigenfrequency study)")
    result = resonance_table(solver.eigen_solve, solver.selected_resonance)
    duffing = solver.duffing_rows()   # sheet_youngs_modulus set: modal mass, k3, amplitude-frequency coefficient
    if duffing is not None and len(duffing) == len(result['rows']):
        result['columns'] = result['columns'] + list(_DUFFING_COLUMNS)
        result['units'] = result['units'] + list(_DUFFING_UNITS)
        result['rows'] = [row + extra[:3] for row, extra in zip(result['rows'], duffing)]
        still = [str(row[0]) for row, resonance, extra in zip(result['rows'], solver.eigen_solve.resonances, duffing)
                 if math.isnan(extra[1]) and not solver.oscillates(resonance)]
        if still:
            result['notes'] = [*result.get('notes', ()), f"no duffing_k3 of resonance {', '.join(still)}: the real part of its "
                               'frequency is not above 0 (overdamped, or the mirror image of another mode), so it does not '
                               'vibrate at a frequency of its own']
        planes = solver.mirror_planes()
        if planes:
            result['notes'] = [*result.get('notes', ()), 'modal_mass and duffing_k3 are those of the whole film: x 2 '
                               f"per mirror plane its film reaches ({', '.join(planes)})"]
    totals = gas_damping_totals(getattr(solver, 'squeeze_films', ()))
    if totals is not None and len(totals) == len(result['rows']):
        result['columns'] = result['columns'] + list(GAS_TABLE_COLUMNS)
        result['units'] = result['units'] + list(GAS_TABLE_UNITS)
        result['rows'] = [row + total for row, total in zip(result['rows'], totals)]
    names, rates = _loss_rate_columns(solver.eigen_solve)
    if names:
        result['columns'] = result['columns'] + list(names)
        result['units'] = result['units'] + ['rad/s'] * len(names)
        result['rows'] = [row + list(extra) for row, extra in zip(result['rows'], rates, strict=True)]
    dilution = solver.dilution_factors()
    if dilution is not None:
        result['columns'] = result['columns'] + [DILUTION_COLUMN]
        result['units'] = result['units'] + ['1']
        result['rows'] = [row + [factor] for row, factor in zip(result['rows'], dilution, strict=True)]
    if duffing and len(duffing[0]) > 3:
        result['columns'] = result['columns'] + [AMPLITUDE_LOSS_COLUMN]
        result['units'] = result['units'] + ['1/m^2']
        result['rows'] = [row + extra[3:] for row, extra in zip(result['rows'], duffing, strict=True)]
    for found in (clamp_columns(solver), extent_columns(solver)):
        if found is not None:
            names, units, rows = found
            result['columns'], result['units'] = result['columns'] + names, result['units'] + units
            result['rows'] = [row + extra for row, extra in zip(result['rows'], rows, strict=True)]
    return result


def _apply_beam_spot_coupling(ctx, solver, feature_spec, values, selection):
    return solver.add_beam_spot(BeamSpotCoupling(feature_spec.name, values))


def _beam_spot_coupling_result(session, solver, coupling, feature_spec, options):
    return coupling.table(solver)


def _beam_spot_memory(values, n_selected_cells, mesh):
    """Host item of one beam_spot_coupling table (first result read; the build's spot check needs no more): the
    quadrature of every element (the window elements without holes, booked as all elements of the estimate)."""
    return MemoryEstimate.from_items(host_items=(
        ('beam spot quadrature (points, Jacobians, weights and index rows of the film elements)',
         beam_spot_host_bytes(mesh.n_elements)),))


def _validate_beam_spot_coupling(vctx, physics_spec, feature_spec, values):
    """Errors with mirror features (symmetry / antisymmetry: the spot would read a mirrored film) or periodic axes;
    a warning for a waist below SPOT_RESOLUTION_ELEMENTS x the smallest element
    size of the mesh estimate (the run notes the size at the spot)."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    mesh, waist = vctx.mesh, values.get('waist')
    if (mesh is not None and mesh.kind == TRIANGLE_MESH and isinstance(waist, (int, float))
            and waist < SPOT_RESOLUTION_ELEMENTS * float(mesh.dx_min)):
        issues.append(Issue('warning', path, f'beam_spot_coupling: waist {waist:.3g} m is below '
                                             f'{SPOT_RESOLUTION_ELEMENTS:g} x the smallest element size '
                                             f'{float(mesh.dx_min):.3g} m of the mesh: the Gaussian spot is '
                                             'under-resolved (spot_overlap, effective_mass and g0 carry an '
                                             'interpolation and quadrature error); refine the mesh at the spot'))
    mirrors = _enabled_features(physics_spec, *_MIRROR_FEATURES)
    if mirrors:
        issues.append(Issue('error', path, f"beam_spot_coupling needs the whole film: remove the mirror feature(s) "
                                           f"{', '.join(feature.name for feature in mirrors)} (a half model's modes "
                                           'and spot overlap are not those of the film)'))
    periodic = _periodic_axes(_settings_of(vctx, physics_spec))
    if periodic:
        issues.append(Issue('error', path, f"beam_spot_coupling is not available in a Bloch cell (periodic axes "
                                           f"{', '.join(periodic)})"))
    return issues


def _rotation(phase_degrees) -> complex:
    """exp(j phase) of a phase in degrees."""
    return cmath.exp(1j * math.radians(float(phase_degrees)))


# ---- validation (CPU only) ----
def _settings_of(vctx, physics_spec):
    return vctx.values(_SETTINGS, physics_spec.settings) or {}


def _outer_faces_of(vctx, feature_spec) -> list:
    try:
        return [name for name in expand_entities(vctx.spec, feature_spec.selection) if name in FACES]
    except (ValueError, KeyError, TypeError):   # reported by the selection checks
        return []


def _validate_boundary_feature(vctx, physics_spec, feature_spec, values):
    """1D: ends only; a line force on a PML face is an error (it lies on the ring's outer side), a clamp / support there
    a warning (held anyway); any of them on a periodic face is an error."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    if vctx.spec.dimensions == 1 and vctx.objects(feature_spec.selection):
        issues.append(Issue('error', path, f"{feature_spec.type} '{feature_spec.name}': a 1D membrane takes the ends "
                                           'x_lo / x_hi only, not object outlines'))
    settings_values = _settings_of(vctx, physics_spec)
    faces = set(_outer_faces_of(vctx, feature_spec))
    on_pml = sorted(set(_pml_faces(settings_values)) & faces)
    if on_pml and feature_spec.type == 'line_force':
        issues.append(Issue('error', path, f"line_force '{feature_spec.name}' on the PML face(s) {', '.join(on_pml)}: "
                                           'it would act on the outer side of the layer; drive inside the window'))
    elif on_pml and feature_spec.type in _MIRROR_FEATURES:
        issues.append(Issue('error', path, f"{feature_spec.type} '{feature_spec.name}' on the PML face(s) "
                                           f"{', '.join(on_pml)}: a mirror plane lies on the window edge and cannot "
                                           'absorb; turn pml_<face> off there'))
    elif on_pml:
        issues.append(Issue('warning', path, f"{feature_spec.type} '{feature_spec.name}' on the PML face(s) "
                                             f"{', '.join(on_pml)}: the outer side of the layer is held already; it "
                                             'does nothing'))
    periodic = sorted(face for face in faces if face[0] in _periodic_axes(settings_values))
    if periodic:
        issues.append(Issue('error', path, f"{feature_spec.type} '{feature_spec.name}' on the periodic face(s) "
                                           f"{', '.join(periodic)}: it would contradict the periodic image; select "
                                           'the other faces or objects inside the cell'))
    if feature_spec.type == 'symmetry':
        issues.extend(_symmetry_overlap_issues(vctx, physics_spec, feature_spec, faces, path))
    if values.get('mobility') is not None:
        issues.extend(_mobility_issues(vctx, physics_spec, settings_values, values['mobility'], on_pml, path))
    return issues


def _mobility_issues(vctx, physics_spec, settings_values, mobility, on_pml, path) -> list:
    """The mobility of a clamped feature: where it has no meaning, where nobody reads it, a value that is no mobility."""
    issues = []
    if vctx.spec.dimensions == 1 and not _materials_setting(vctx, WIDTH_ARRAY):
        issues.append(Issue('error', path, f'mobility in a 1D model needs {WIDTH_ARRAY} on the film: without it the film is '
                                           'endless along y and its force on the clamp too'))
    if _periodic_axes(settings_values):
        issues.append(Issue('error', path, 'mobility in a Bloch cell: the clamps of all cells move one support together; '
                                           'take a model without periodic faces'))
    if on_pml:
        issues.append(Issue('error', path, f"mobility on the PML face(s) {', '.join(on_pml)}: no film is clamped there"))
    if vctx.study_type != EIGENFREQUENCY_STUDY or not _enabled_features(physics_spec, 'resonance_table'):
        issues.append(Issue('warning', path, 'mobility does nothing here: only the resonance_table of an eigenfrequency study '
                                             'lists the loss into the clamps'))
    frequency = settings_values.get('target_frequency') or 0.0
    if frequency > 0.0 or 'f' not in mobility.names:
        try:
            value = float(mobility.evaluate({**vctx.parameters, 'f': frequency}))
        except (ExpressionError, ArithmeticError, TypeError, ValueError) as error:
            return [*issues, Issue('error', path, f'mobility at {frequency:.6g} Hz: {error}')]
        if not 0.0 <= value < math.inf:
            issues.append(Issue('error', path, f'mobility is {value:.4g} m/(s N) at {frequency:.6g} Hz: it must be >= 0 (the '
                                               'real part, with the sign for which the support takes power)'))
    return issues


_MIRROR_FEATURES = ('symmetry', 'antisymmetry')
_FACE_HOLDS = ('clamped', 'simply_supported', 'antisymmetry')   # w = 0 on the face
_LINE_HOLDS = ('clamped_line', 'simply_supported_line')


def _symmetry_overlap_issues(vctx, physics_spec, feature_spec, faces, path) -> list:
    """Warning when a face of a symmetry feature is also held (w = 0) by another enabled feature: the hold wins."""
    held = set()
    for feature in physics_spec.features:
        if feature.enabled and feature.type in _FACE_HOLDS:
            held |= faces & set(_outer_faces_of(vctx, feature))
    if not held:
        return []
    return [Issue('warning', path, f"symmetry '{feature_spec.name}': {', '.join(sorted(held))} is also held (clamped, "
                                   'simply supported or antisymmetry), which wins there: the face is no even mirror')]


def _validate_line_hold(vctx, physics_spec, feature_spec, values):
    """clamped_line / simply_supported_line: warnings for a line end on a periodic side whose image is not the line's
    other end (the image is held only if another line holds it) and for a line reaching beyond the window (the mesher
    drops the part outside)."""
    size = vctx.domain_size
    if size is None:
        return []
    path = feature_path(physics_spec, feature_spec)
    settings_values = _settings_of(vctx, physics_spec)
    periodic, shift = _periodic_axes(settings_values), periodic_shift_of(settings_values)
    tolerance = 1e-9 * max(size)
    issues = []
    for name in vctx.objects(feature_spec.selection):
        shape = vctx.shapes.get(name)
        if shape is None or shape.kind != 'line':
            continue
        ends = ((shape.values['x0'], shape.values['y0']), (shape.values['x1'], shape.values['y1']))
        if any(not -tolerance <= end[axis] <= size[axis] + tolerance for end in ends for axis in (0, 1)):
            issues.append(Issue('warning', path, f"{feature_spec.type} '{feature_spec.name}': line '{name}' reaches "
                                                 'beyond the window; only its part inside the window is held'))
        sides = set()
        for end in ends:
            for side, imaged in lattice_images(end, size, periodic, shift):
                if not any(math.dist(imaged, other) <= tolerance for other in ends):   # a line spanning the period
                    sides.add(side)
        if sides:
            issues.append(Issue('warning', path, f"{feature_spec.type} '{feature_spec.name}': line '{name}' ends on the "
                                                 f"periodic side(s) {', '.join(sorted(sides))}: its periodic image is "
                                                 'held only if another line holds it there; keep the line off the '
                                                 'periodic sides or across the whole period'))
    return issues


def _validate_port(vctx, physics_spec, feature_spec, values):
    """Triangle meshes; frequency_response, or eigenfrequency with one target_frequency > 0 (no search targets /
    band, no Bloch cell; incident modes ignored there); one outer face, not a PML or periodic face; ports sharing a
    face on non-overlapping sections; incident_mode <= mode_count."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    name = feature_spec.name
    if vctx.spec.dimensions == 1 or not on_triangles(vctx, physics_spec):
        issues.append(Issue('error', path, f"port '{name}': ports need a 2D model on a triangle mesh"))
    settings_values = _settings_of(vctx, physics_spec)
    if vctx.study_type == EIGENFREQUENCY_STUDY:
        if eigen_search(vctx.spec) != 'nearest':
            issues.append(Issue('error', path, f"port '{name}': an eigenfrequency study with ports searches the "
                                               f"resonances nearest one target_frequency (search "
                                               f"'{eigen_search(vctx.spec)}' is not available with ports)"))
        if not settings_values.get('target_frequency'):
            issues.append(Issue('error', path, f"port '{name}': an eigenfrequency study with ports needs "
                                               'target_frequency > 0 (the port terms depend on the frequency; the '
                                               'resonances are refined from there)'))
        if values.get('incident_mode') or values.get('incident_modes'):
            issues.append(Issue('warning', path, f"port '{name}': incident modes are ignored in an "
                                                 f'{EIGENFREQUENCY_STUDY} study (the port only absorbs)'))
    elif vctx.study_type not in _DRIVEN_STUDIES:
        issues.append(Issue('error', path, f"port '{name}' works in a {' / '.join(_DRIVEN_STUDIES)} or "
                                           f'{EIGENFREQUENCY_STUDY} study (this model runs {vctx.study_type})'))
    if _periodic_axes(settings_values):
        issues.append(Issue('error', path, f"port '{name}': ports are not available in a Bloch cell (periodic axes)"))
    start, end = values.get('section_start'), values.get('section_end')
    if (start is None) != (end is None):
        issues.append(Issue('error', path, f"port '{name}': give both section_start and section_end (or neither: the "
                                           'whole face)'))
    elif start is not None and not end > start:
        issues.append(Issue('error', path, f"port '{name}': section_end must exceed section_start"))
    faces = _outer_faces_of(vctx, feature_spec)
    if len(faces) != 1:
        issues.append(Issue('error', path, f"port '{feature_spec.name}' needs exactly one outer face, got "
                                           f"{', '.join(faces) or 'none'}"))
    for face in faces:
        if face in _pml_faces(settings_values):
            issues.append(Issue('error', path, f"port '{feature_spec.name}' on the PML face {face}: a port absorbs "
                                               'itself; turn pml_' + face + ' off'))
        if face[0] in _periodic_axes(settings_values):
            issues.append(Issue('error', path, f"port '{feature_spec.name}' on the periodic face {face}"))
        issues.extend(refusal_issue(vctx.spec, path, f"port '{name}': {holder.type} '{holder.name}' sits on its face "
                                                     f'{face}. {HELD_PORT_ADVICE}', HELD_PORT_CONSEQUENCE)
                      for holder in _enabled_features(physics_spec, *_FACE_HOLDS, 'symmetry')
                      if face in _outer_faces_of(vctx, holder))
        for other in physics_spec.features:
            if (not other.enabled or other.type != 'port' or other.name == feature_spec.name
                    or face not in _outer_faces_of(vctx, other)):
                continue
            other_values = vctx.values(_PORT_PARAMS, other.params) or {}   # None: its own checks report it
            sections = [(start, end), (other_values.get('section_start'), other_values.get('section_end'))]
            if any(low is None or high is None for low, high in sections):
                issues.append(Issue('error', path, f"port '{name}' shares {face} with port '{other.name}': ports on "
                                                   'one face need section_start / section_end (non-overlapping '
                                                   'sections)'))
            elif min(sections[0][1], sections[1][1]) > max(sections[0][0], sections[1][0]):
                issues.append(Issue('error', path, f"port '{name}' overlaps port '{other.name}' on {face}: their "
                                                   'sections must not overlap (touching ends are fine)'))
        walls = sorted({wall for feature in _enabled_features(physics_spec, 'symmetry')
                        for wall in _outer_faces_of(vctx, feature) if wall[0] != face[0]})
        if len(walls) == 2:
            issues.append(Issue('warning', path, f"port '{feature_spec.name}' on {face}: symmetry on both {walls[0]} "
                                                 f"and {walls[1]}; a guide reaching both has two free walls (a constant "
                                                 'mode), which the run refuses: hold one of them'))
    issues.extend(_incident_issues(vctx, physics_spec, feature_spec, values, path))
    return issues


def _incident_issues(vctx, physics_spec, feature_spec, values, path) -> list:
    """Incident modes within mode_count (2 mode_count when a mirror feature may end the guide: unfolded numbering),
    incident_modes whole numbers with matching amplitude / phase lists; warnings for ignored values."""
    mirrored = any(name in FACES for feature in _enabled_features(physics_spec, *_MIRROR_FEATURES)
                   for name in _outer_faces_of(vctx, feature))
    count = values.get('mode_count', 1) or 1
    limit = 2 * count if mirrored else count
    text = f"mode_count {count}" + (' (x 2: numbered on the unfolded guide of a mirror face)' if mirrored else '')
    name = feature_spec.name
    issues = []
    modes = values.get('incident_modes') or []
    if values.get('incident_mode', 0) > limit:
        issues.append(Issue('error', path, f"port '{name}': incident_mode {values['incident_mode']} exceeds {text}"))
    if modes and values.get('incident_mode', 0):
        issues.append(Issue('warning', path, f"port '{name}': incident_modes is given, so incident_mode "
                                             f"{values['incident_mode']} is ignored"))
    bad = [mode for mode in modes if mode != int(mode) or not 1 <= mode <= limit]
    if bad:
        issues.append(Issue('error', path, f"port '{name}': incident_modes {', '.join(f'{mode:g}' for mode in bad)} are "
                                           f'not whole numbers from 1 to {limit} ({text})'))
    for list_name in ('incident_amplitudes', 'incident_phases'):
        given = values.get(list_name) or []
        if given and not modes:
            issues.append(Issue('warning', path, f"port '{name}': {list_name} is ignored without incident_modes"))
        elif given and len(given) != len(modes):
            issues.append(Issue('error', path, f"port '{name}': {list_name} has {len(given)} entries, incident_modes "
                                               f'{len(modes)}: give one per mode (or leave it empty)'))
    return issues


def _validate_mode_projection(vctx, physics_spec, feature_spec, values):
    """Triangle meshes; cross_end > cross_start and end > start when given; result_axis
    'frequency': average_end >= average_start, the window overlapping start .. end, a warning outside
    frequency_response."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    if vctx.spec.dimensions == 1 or not on_triangles(vctx, physics_spec):
        issues.append(Issue('error', path, f"mode_projection '{feature_spec.name}' needs a 2D model on a triangle "
                                           'mesh'))
    for low, high in (('cross_start', 'cross_end'), ('start', 'end')):
        if values.get(low) is not None and values.get(high) is not None and not values[high] > values[low]:
            issues.append(Issue('error', path, f"mode_projection '{feature_spec.name}': {high} must exceed {low}"))
    if values.get('result_axis') != 'frequency':
        return issues
    if vctx.study_type != FREQUENCY_RESPONSE_STUDY:
        issues.append(Issue('warning', path, f"mode_projection '{feature_spec.name}': result_axis 'frequency' records "
                                             f'only in a {FREQUENCY_RESPONSE_STUDY} study (this model runs '
                                             f'{vctx.study_type}): its result will be missing'))
    average_start, average_end = values.get('average_start'), values.get('average_end')
    if average_start is not None and average_end is not None and average_end < average_start:
        issues.append(Issue('error', path, f"mode_projection '{feature_spec.name}': average_end must not be below "
                                           'average_start'))
    if ((average_end is not None and values.get('start') is not None and average_end < values['start'])
            or (average_start is not None and values.get('end') is not None and average_start > values['end'])):
        issues.append(Issue('error', path, f"mode_projection '{feature_spec.name}': the averaging window lies outside "
                                           'the sampled positions start .. end'))
    return issues


def _validate_squeeze_film(vctx, physics_spec, feature_spec, values):
    """Warning outside the eigenfrequency study; refused in a Bloch cell (core.model_check overrides it); error for a
    closed incompressible film (vents none); warning beyond the Veijola Knudsen range."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    if vctx.study_type != EIGENFREQUENCY_STUDY:
        issues.append(Issue('warning', path, f'squeeze_film_damping is evaluated per resonance by the '
                                             f'{EIGENFREQUENCY_STUDY} study only (it does not damp a driven response); '
                                             f'this {vctx.study_type} study ignores it'))
    if _periodic_axes(_settings_of(vctx, physics_spec)):
        issues.append(refusal_issue(vctx.spec, path, 'squeeze_film_damping in a Bloch cell (periodic axes): its '
                                    'footprint has no periodic pressure condition', BLOCH_FILM_CONSEQUENCE))
    issues.extend(film_gas_issues(plain_values(values, vctx.parameters), path, closed=values.get('vents') == 'none'))
    return issues


def _validate_resonance_table(vctx, physics_spec, feature_spec, values):
    """Errors for min_region_fraction > 0 without a selection and for a
    second resonance_table with a selection."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    selected = bool(feature_spec.selection)
    if (values.get('min_region_fraction') or 0.0) > 0.0 and not selected:
        issues.append(Issue('error', path, f"resonance_table '{feature_spec.name}': min_region_fraction > 0 needs a "
                                           'domain selection (the region)'))
    if selected:
        others = [feature.name for feature in _enabled_features(physics_spec, 'resonance_table')
                  if feature.name != feature_spec.name and feature.selection]
        if others:
            issues.append(Issue('error', path, f"resonance_table '{feature_spec.name}' and {', '.join(others)} both "
                                               'select a region: one region per physics'))
    return issues


def _validate_line_force_line(vctx, physics_spec, feature_spec, values):
    """Triangle meshes only (line objects are embedded mesh edges there)."""
    if vctx.spec.dimensions == 1 or not on_triangles(vctx, physics_spec):
        return [Issue('error', feature_path(physics_spec, feature_spec),
                      f"line_force_line '{feature_spec.name}' needs a 2D model on a triangle mesh")]
    return []


def _material_issues(vctx, physics_spec, path, one_d):
    """Once per model: a negative areal density (error), no selected material with areal_density > 0 (error), a
    compressive tension (info), tension_xy in a 1D model (warning: ignored)."""
    if not reports_model_checks(vctx, physics_spec, MEMBRANE_TYPE_NAME):
        return []
    issues, any_mass = [], False
    parameters = vctx.parameters
    for material, properties, _ in selected_material_data(vctx.spec):   # unresolved ones: reported at the material
        density = properties.get('areal_density')
        any_mass = any_mass or evaluates_to(density, parameters, lambda value: value > 0.0)
        material_path = ('material', material.name)
        if evaluates_to(density, parameters, lambda value: value < 0.0):
            issues.append(Issue('error', material_path, f"material '{material.name}': areal_density must be >= 0"))
        compressive = [name for name in ('tension', 'tension_xx', 'tension_yy')
                       if evaluates_to(properties.get(name), parameters, lambda value: value < 0.0)]
        if compressive:
            issues.append(Issue('info', material_path,
                                f"material '{material.name}' sets a compressive {', '.join(compressive)} < 0: the "
                                'membrane has no restoring force there: a film without bending_stiffness is refused where '
                                'the total tension is compressive on more than a tenth of it'))
        if one_d and evaluates_to(properties.get('tension_xy'), parameters, lambda value: value != 0.0):
            issues.append(Issue('warning', material_path, f"material '{material.name}' sets tension_xy, which a 1D "
                                                          'membrane ignores'))
    if not any_mass:
        issues.append(Issue('error', path, 'no selected material sets areal_density > 0: the membrane has no mass '
                                           '(assign a material with tension and areal_density)'))
    return issues


def _rise_known(context) -> bool:
    """A film without plate elements whose materials tell its bending stiffness (MembraneBase.film_rigidity; estimates)."""
    return not _plate(context) and bool(
        context.material_sets(FILM_BENDING_ARRAY)
        or context.material_sets('youngs_modulus') and (
            context.material_sets(SHEET_MODULUS_ARRAY) or context.material_sets('rho')
            or any(coupling.type == 'solid_membrane_tension' for coupling in context.spec.couplings)))


def _materials_setting(vctx, name) -> list:
    """Names of the spec materials whose effective properties set `name` (any value, any selection: as
    meshing.optional_material_arrays, which allocates the array the solver reads as present)."""
    return [material.name for material, properties, _ in merged_materials(vctx)
            if properties is not None and properties.get(name) is not None]   # None: reported at the material


def _ring_layers(vctx, physics_spec):
    """pml_layers of the physics' MeshSpec as an int, None when it is empty (one layer per cell), not a plain number or
    the mesh is unknown."""
    try:
        return int(vctx.spec.mesh_of(physics_spec).pml_layers)
    except (KeyError, ValueError, TypeError):
        return None


def _enabled_features(physics_spec, *types) -> list:
    return [feature for feature in physics_spec.features if feature.enabled and feature.type in types]


def _bending_issues(vctx, physics_spec, settings_values, path, one_d) -> list:
    """A plate (some material sets bending_stiffness): quadratic elements on triangles (a PML is the stretched plate
    form, ports take the numeric plate strip modes: a warning under parity_sectors); 1D: info."""
    plates = _materials_setting(vctx, BENDING_ARRAY)
    if not plates:
        return []
    names = ', '.join(plates)
    if one_d:
        return [Issue('info', path, f'bending_stiffness (material(s) {names}): Hermite cubic line elements (w and w\'); '
                                    'the discretization setting does not apply')]
    issues = []
    if settings_values.get(DISCRETIZATION_SETTING) == 'linear':
        issues.append(Issue('error', path, f'bending_stiffness (material(s) {names}) needs discretization quadratic (the '
                                           'interior penalty plate form uses second derivatives)'))
    cells, layers = int(settings_values.get('pml_cells') or DEFAULT_PML_CELLS), _ring_layers(vctx, physics_spec)
    # the stretch targets the propagating plate wave; its evanescent partner only gains a phase, so the ring must
    # resolve it per cell (a weaker stretch reflected more)
    if _pml_faces(settings_values) and layers is not None and layers < cells:
        issues.append(Issue('warning', path, f'bending_stiffness (material(s) {names}) with a PML: the mesh ring has '
                                             f'pml_layers {layers} element layers across pml_cells {cells} x dx, so they '
                                             'are thicker than dx and the stretched ring under-resolves the plate waves '
                                             'and reflects (8 layers across 24 cells: 79 % in amplitude, 24 layers: '
                                             '0.4 %); leave the mesh pml_layers empty (one layer per cell)'))
    ports = _enabled_features(physics_spec, 'port')
    if ports and _study_values(vctx.spec, vctx.registry, vctx.parameters).get('parity_sectors'):
        issues.append(Issue('warning', path, f"bending_stiffness (material(s) {names}) with parity_sectors: a port "
                                             f"({', '.join(feature.name for feature in ports)}) whose face has bending "
                                             'stiffness and whose guide ends on a mirror face is refused at the build '
                                             '(plate port modes are not combined over sectors): run the full model'))
    return issues


def _bending_loss_issues(vctx, settings_values) -> list:
    """bending_loss_factor: errors without a bending stiffness in the same material, with the film's and the plate's
    stiffness in one model, off quadratic elements; a warning for a film stiffness that no loss reads."""
    issues, parameters = [], vctx.parameters
    plates, films = _materials_setting(vctx, BENDING_ARRAY), _materials_setting(vctx, FILM_BENDING_ARRAY)
    for material, properties, _ in selected_material_data(vctx.spec):
        path = ('material', material.name)

        def nonzero(name, properties=properties):
            return evaluates_to(properties.get(name), parameters, lambda value: value != 0.0)
        if nonzero(BENDING_LOSS_ARRAY):
            if properties.get(BENDING_ARRAY) is None and properties.get(FILM_BENDING_ARRAY) is None:
                issues.append(Issue('error', path, f'{BENDING_LOSS_ARRAY} needs the bending stiffness E h^3 / (12 (1 - '
                                                   f'nu^2)) it acts on: set {BENDING_ARRAY} (a plate, right for every '
                                                   'film, ribbons too; its mesh must resolve the clamped edges) or '
                                                   f'{FILM_BENDING_ARRAY} (no fine mesh; only 1D models and films held '
                                                   'all round). A Q measured on the film belongs in loss_factor = '
                                                   '1 / Q'))
            elif not plates and settings_values.get(DISCRETIZATION_SETTING) == 'linear':
                issues.append(Issue('error', path, f'{BENDING_LOSS_ARRAY} needs discretization quadratic (the curvature '
                                                   'of the film)'))
        elif nonzero(FILM_BENDING_ARRAY) and properties.get(BENDING_LOSS_ARRAY) is None:
            issues.append(Issue('warning', path, f'{FILM_BENDING_ARRAY} is read by {BENDING_LOSS_ARRAY} alone, which '
                                                 'this material does not set: the film neither bends nor loses anything '
                                                 'by it. Set the loss factor of the material, or bending_stiffness for a '
                                                 'plate'))
    if plates and films:
        issues.append(Issue('error', ('material', films[0]),
                            f"{FILM_BENDING_ARRAY} (material(s) {', '.join(films)}) and {BENDING_ARRAY} "
                            f"({', '.join(plates)}) in one model: with {BENDING_ARRAY} the whole film is a plate, whose "
                            'bending is solved; use one of the two in every material'))
    return issues


def _periodic_issues(vctx, physics_spec, settings_values, path, one_d) -> list:
    """Bloch cells: warning per bloch_k on a non-periodic axis; errors in 1D / off triangles, outside the eigenfrequency
    study, with a PML on a periodic axis, and for a free cell at target_frequency 0 with every bloch_k 0."""
    periodic = _periodic_axes(settings_values)
    issues = [Issue('warning', path, f'bloch_k{axis} = {_bloch_wavenumber(settings_values, axis):.4g} rad/m is ignored: '
                                     f'periodic_{axis} is off')
              for axis in _AXES if axis not in periodic and _bloch_wavenumber(settings_values, axis) != 0.0]
    issues.extend(periodic_shift_issues(vctx, physics_spec, settings_values, path))
    if not periodic:
        return issues
    names = ', '.join(periodic)
    if one_d or not on_triangles(vctx, physics_spec):
        issues.append(Issue('error', path, f'periodic axes ({names}) need a 2D model on a triangle mesh'))
        return issues
    if vctx.study_type != EIGENFREQUENCY_STUDY:
        issues.append(Issue('error', path, f'periodic axes ({names}) are solved by the {EIGENFREQUENCY_STUDY} study '
                                           f'only (Bloch bands per k); this model runs {vctx.study_type}'))
    ringed = [face for face in _pml_faces(settings_values) if face[0] in periodic]
    if ringed:
        issues.append(Issue('error', path, f"PML on the periodic face(s) {', '.join(ringed)}: a periodic axis has no "
                                           'absorbing ring'))
    trivial = all(_bloch_wavenumber(settings_values, axis) == 0.0 for axis in periodic)
    if trivial and not settings_values.get('target_frequency') and not _enabled_features(
            physics_spec, *_FACE_HOLDS, *_LINE_HOLDS):
        issues.append(Issue('error', path, 'with every periodic bloch_k 0 and nothing clamped the cell moves rigidly at '
                                           '0 Hz (K - 0 M is singular): set target_frequency > 0, a bloch_k != 0 or a '
                                           'clamp'))
    return issues


def _solver_issues(vctx, physics_spec, settings_values, path, one_d) -> list:
    """1D: a cuDSS or MUMPS / PARDISO 'linear' node is an error (the small banded line factor stays on host SuperLU);
    triangles: the host SuperLU size rule (SPLU_* limits on the P1 / P2 dofs of the mesh) of the factor the study uses
    (superlu_sized)."""
    solvers = vctx.solvers(physics_spec) or {}
    linear = solvers.get('linear')
    cudss_linear = linear is not None and linear.values.get('back_end') in CUDSS_BACK_ENDS
    if one_d:
        if not cudss_linear and host_direct_back_end(solvers) is None:
            return []
        return [Issue('error', path, f"linear solver '{linear.node}': a 1D membrane factorises its small banded line "
                                     "operator on the host; use Automatic or back_end 'auto' / 'scipy_splu' (cuDSS, "
                                     'MUMPS and PARDISO serve triangle meshes)')]
    mesh = vctx.mesh
    if mesh is None or mesh.kind != TRIANGLE_MESH:
        return []
    if vctx.study_type in (*_DRIVEN_STUDIES, TIME_DEPENDENT_STUDY):
        role = 'linear'
        remedy = ("assign a sparse_direct solver node with back_end 'cudss' or 'cudss_mixed' (GPU backend) as the "
                  "membrane's linear solver, coarsen the mesh or take " + host_library_remedy())
    elif vctx.study_type == EIGENFREQUENCY_STUDY:
        role = 'eigen'
        remedy = ("assign an arpack_shift_invert solver node with factorization 'cudss' (GPU backend) as the "
                  "membrane's eigen solver, coarsen the mesh or take " + host_library_remedy())
    else:
        return []
    order = element_order(settings_values)
    unknowns = int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0)
    if not superlu_sized(vctx, physics_spec, unknowns, role):
        return []
    text = f'up to ~{unknowns:,} complex unknowns (P{order} dofs of the mesh, hole elements included)'
    if unknowns > SPLU_LIMIT_UNKNOWNS:
        return [Issue('error', path, f'{text} exceed the {SPLU_LIMIT_UNKNOWNS:,} limit of the host SuperLU factor: '
                                     f'its factors would fill the host memory; {remedy}')]
    if unknowns > SPLU_WARN_UNKNOWNS:
        return [Issue('warning', path, f'{text} exceed ~{SPLU_WARN_UNKNOWNS:,}, the practical size of the host '
                                       f'SuperLU factor; {remedy}')]
    return []


def _validate_membrane(vctx, physics_spec, settings_values):
    """Mesh kind (triangles in 2D, a 1D model on the tensor grid), axial_wavenumber in 1D only, PML on triangles only
    with a reference frequency in an eigenfrequency study, plates, Bloch cells, scipy, solver sizes, materials."""
    path = ('physics', physics_spec.name)
    issues = []
    if not scipy_available():
        issues.append(Issue('error', path, 'the membrane solves on the host with scipy (sparse factorisations, '
                                           'ARPACK), which is not installed: pip install scipy'))
    one_d = vctx.spec.dimensions == 1
    pml = _pml_faces(settings_values)
    if not one_d and not on_triangles(vctx, physics_spec):
        issues.append(Issue('error', path, 'a 2D membrane runs on a triangle mesh (MeshSpec kind triangles); '
                                           'rectangular cells serve 1D models only'))
    if one_d and pml:
        issues.append(Issue('error', path, f"PML on {', '.join(pml)}: a 1D membrane has no PML (clamp or free its "
                                           'ends)'))
    if not one_d and settings_values.get('axial_wavenumber'):
        issues.append(Issue('error', path, 'axial_wavenumber applies to 1D models only (a 2D membrane draws its y '
                                           'direction): set it to 0'))
    if pml and vctx.study_type == EIGENFREQUENCY_STUDY and not (settings_values.get('target_frequency')
                                                                 or settings_values.get('pml_frequency')):
        issues.append(Issue('error', path, 'a PML needs a reference frequency in an eigenfrequency study: set '
                                           'target_frequency > 0 (or pml_frequency)'))
    issues.extend(_bending_issues(vctx, physics_spec, settings_values, path, one_d))
    if reports_model_checks(vctx, physics_spec, MEMBRANE_TYPE_NAME):
        issues.extend(_bending_loss_issues(vctx, settings_values))
    issues.extend(_periodic_issues(vctx, physics_spec, settings_values, path, one_d))
    issues.extend(_solver_issues(vctx, physics_spec, settings_values, path, one_d))
    issues.extend(_sweep_issues(vctx, physics_spec, settings_values, path))
    issues.extend(_material_issues(vctx, physics_spec, path, one_d))
    issues.extend(_parity_sector_issues(vctx, physics_spec))
    issues.extend(held_face_issues(vctx, physics_spec, _FACE_HOLDS, ('line_force',), 'the displacement'))
    issues.extend(transient_issues(vctx, physics_spec, settings_values, path, pml, _periodic_axes(settings_values),
                                   one_d))
    issues.extend(_stretching_issues(vctx, physics_spec, settings_values, path))
    issues.extend(_ribbon_issues(vctx, settings_values, path, one_d))
    issues.extend(steady_state_issues(vctx, physics_spec, settings_values, path,
                                      _study_values(vctx.spec, vctx.registry, vctx.parameters)))
    issues.extend(_port_eigen_issues(vctx, physics_spec, path))
    issues.extend(pull_in_issues(vctx, physics_spec, path))
    return issues


def _port_eigen_issues(vctx, physics_spec, path) -> list:
    """Eigenfrequency with ports (port_resonances.py: K - omega^2 M + Z(omega)): errors with rayleigh damping and with
    a resonance_table region, which the port refinement does not carry."""
    if vctx.study_type != EIGENFREQUENCY_STUDY or not _enabled_features(physics_spec, 'port'):
        return []
    issues = []
    if any(evaluates_to(properties.get(name), vctx.parameters, lambda value: value != 0.0)
           for _, properties, _ in selected_material_data(vctx.spec) for name in (ALPHA_ARRAY, BETA_ARRAY)):
        issues.append(Issue('error', path, 'an eigenfrequency study with ports takes no rayleigh_alpha / '
                                           'rayleigh_beta (the port refinement has no damping term j omega C); use '
                                           'loss_factor there'))
    if any(feature.name == INTERNAL_LOSS for feature in _enabled_features(physics_spec, 'port')):
        issues.append(Issue('error', path, f"a port named '{INTERNAL_LOSS}' clashes with the resonance_table column "
                                           f'{LOSS_RATE_COLUMN}{INTERNAL_LOSS} (the loss inside the film): rename it'))
    if any(feature.selection for feature in _enabled_features(physics_spec, 'resonance_table')):
        issues.append(Issue('error', path, 'an eigenfrequency study with ports takes no resonance_table region (the '
                                           'port refinement does not evaluate region_energy_fraction)'))
    return issues


def _stretching_issues(vctx, physics_spec, settings_values, path) -> list:
    """sheet_youngs_modulus: errors for a material that sets it without plate_poisson_ratio, in a Bloch cell (periodic
    axes) and in a 1D cross-section of a wave along y; an info in a frequency_response study (linear there)."""
    issues, stretches = [], False
    for material, properties, _ in selected_material_data(vctx.spec):
        if not evaluates_to(properties.get(SHEET_MODULUS_ARRAY), vctx.parameters, lambda value: value != 0.0):
            if evaluates_to(properties.get(STRETCHING_LOSS_ARRAY), vctx.parameters, lambda value: value != 0.0):
                issues.append(Issue('error', ('material', material.name), f'{STRETCHING_LOSS_ARRAY} is the loss of '
                                    f'{SHEET_MODULUS_ARRAY}, which this material does not set'))
            continue
        stretches = True
        if properties.get(POISSON_ARRAY) is None:
            issues.append(Issue('error', ('material', material.name),
                                'sheet_youngs_modulus needs plate_poisson_ratio, which sets the tension along and '
                                'across the stretch (0 only for a film that does not contract, or a narrow string)'))
    if not stretches:
        return []
    if _periodic_axes(settings_values):
        issues.append(Issue('error', path, 'sheet_youngs_modulus (Duffing coefficients, stretching nonlinearity) is '
                                           'not available in a Bloch cell: the stretching of a Bloch mode does not '
                                           'repeat from cell to cell'))
    if vctx.spec.dimensions == 1 and settings_values.get('axial_wavenumber'):
        issues.append(Issue('error', path, 'sheet_youngs_modulus with an axial_wavenumber: the stretching of a wave '
                                           'along the guide is not solved in a 1D cross-section'))
    if vctx.study_type == FREQUENCY_RESPONSE_STUDY and not rest_features(physics_spec):
        issues.append(Issue('info', path, 'sheet_youngs_modulus is read by the eigenfrequency (Duffing columns of the '
                                          'resonance_table), nonlinear_vibration and time_dependent studies; the '
                                          'frequency_response study stays linear: for the steady states of a strong '
                                          f'drive run a {NONLINEAR_VIBRATION_STUDY} study'))
    return issues


def _ribbon_issues(vctx, settings_values, path, one_d) -> list:
    """ribbon_width and tension_before_release: 1D models without an axial wavenumber, the width on the whole film, the
    release with the elastic constants."""
    released = settings_values.get('tension_before_release')
    widths = _materials_setting(vctx, WIDTH_ARRAY)
    if not widths:
        return [Issue('error', path, f'tension_before_release works out the release of a ribbon: set {WIDTH_ARRAY} on its '
                                     'materials (1D models; in 2D solve it with solid_mechanics and '
                                     'solid_membrane_tension)')] if released else []
    issues = []
    if not one_d:
        issues.append(Issue('error', ('material', widths[0]), f'{WIDTH_ARRAY} is the width of a ribbon in a 1D model; a 2D '
                                                              'model draws it'))
    if settings_values.get('axial_wavenumber'):
        issues.append(Issue('error', path, f'{WIDTH_ARRAY} with an axial_wavenumber: a wave along y has no ribbon of a width'))
    for material, properties, _ in selected_material_data(vctx.spec):
        if not evaluates_to(properties.get('areal_density'), vctx.parameters, lambda value: value > 0.0):
            continue
        material_path, width = ('material', material.name), properties.get(WIDTH_ARRAY)
        if width is None or evaluates_to(width, vctx.parameters, lambda value: value <= 0.0) and not isinstance(width, str):
            issues.append(Issue('error', material_path, f'{WIDTH_ARRAY} must be set and > 0 on the whole film'))
        missing = [name for name in (SHEET_MODULUS_ARRAY, POISSON_ARRAY) if properties.get(name) is None]
        if released and missing:
            issues.append(Issue('error', material_path, f"tension_before_release needs {' and '.join(missing)}"))
    return issues


def _parity_sector_issues(vctx, physics_spec) -> list:
    """Study setting parity_sectors on: errors for a symmetry / antisymmetry feature selecting a sector face together
    with other entities (they would keep one type while the face flips) and for a clamped / simply_supported face
    that is a sector face (no mirror there)."""
    if not _study_values(vctx.spec, vctx.registry, vctx.parameters).get('parity_sectors'):
        return []
    faces = set(mirror_faces(vctx.spec))
    issues = []
    for feature in _enabled_features(physics_spec, *_MIRROR_FEATURES):
        try:
            entities = expand_entities(vctx.spec, feature.selection)
        except (ValueError, KeyError, TypeError):   # reported by the selection checks
            continue
        on_planes = [name for name in entities if name in faces]
        others = [name for name in entities if name not in faces]
        if on_planes and others:
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                f"{feature.type} '{feature.name}' selects the parity-sector face(s) "
                                f"{', '.join(on_planes)} together with {', '.join(others)}: the sectors swap the "
                                'feature on the mirror faces only; give the other entities a feature of their own'))
    for feature in _enabled_features(physics_spec, 'clamped', 'simply_supported'):
        held = sorted(faces & set(_outer_faces_of(vctx, feature)))
        if held:
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                f"{feature.type} '{feature.name}' holds the parity-sector face(s) {', '.join(held)}: a "
                                'mirror plane of the sector runs must be free (symmetry) or odd (antisymmetry) only; '
                                'remove the hold there or switch parity_sectors off'))
    return issues


def _study_values(spec, registry, parameters) -> dict:
    """Resolved settings of the model's study ({} when they do not resolve: reported by validate)."""
    study = spec.study
    try:
        return resolve_values(registry.study_type(study.type).params,
                              study.settings if isinstance(study.settings, dict) else {}, parameters)
    except (KeyError, ValueError, TypeError):
        return {}


def _loss_factors(vctx):
    """Set of the loss_factor values of the selected materials (unset = 0), None when one is not a plain number."""
    values = set()
    for _, properties, _ in selected_material_data(vctx.spec):   # unresolved ones: reported at the material
        seen = []
        value = properties.get(LOSS_ARRAY)
        if value is None:
            seen.append(0.0)
        elif evaluates_to(value, vctx.parameters, lambda number: seen.append(float(number)) is None) and not seen:
            return None   # field / state dependent
        values.update(seen)
    return values


def _sweep_issues(vctx, physics_spec, settings_values, path) -> list:
    """frequency_response sweep_method adaptive / modal: ports are an error; modal warns for a PML or a loss_factor that
    differs between materials (the modes then do not decouple the response)."""
    if vctx.study_type != FREQUENCY_RESPONSE_STUDY:
        return []
    method = _study_values(vctx.spec, vctx.registry, vctx.parameters).get('sweep_method', 'direct')
    if method == 'direct':
        return []
    issues = []
    ports = _enabled_features(physics_spec, 'port')
    if ports:
        issues.append(Issue('error', path, f"sweep_method '{method}': ports "
                                           f"({', '.join(feature.name for feature in ports)}) add frequency-dependent "
                                           "boundary terms a reduced sweep does not handle yet; use sweep_method "
                                           "'direct'"))
    if method != 'modal':
        return issues
    viscous = [name for name in (ALPHA_ARRAY, BETA_ARRAY) if _materials_setting(vctx, name)]
    if viscous:
        issues.append(Issue('error', path, f"sweep_method 'modal' with viscous damping ({', '.join(viscous)}): the "
                                           "modal basis comes from the undamped pencil; use sweep_method 'adaptive'"))
    if _pml_faces(settings_values):
        issues.append(Issue('warning', path, "sweep_method 'modal' with a PML: the stretched modes do not decouple the "
                                             'response; check the logged residual and verified error, or use '
                                             "sweep_method 'adaptive'"))
    losses = _loss_factors(vctx)
    if losses is None or len(losses) > 1:
        issues.append(Issue('warning', path, "sweep_method 'modal' with a loss_factor that differs between materials "
                                             '(or depends on position): the modes do not decouple the loss, so the '
                                             "modal result is approximate; check the logged residual or use 'adaptive'"))
    if _materials_setting(vctx, BENDING_LOSS_ARRAY):
        issues.append(Issue('warning', path, f"sweep_method 'modal' with {BENDING_LOSS_ARRAY}: the loss sits at the "
                                             'clamped edges, so the modes do not decouple it; check the logged residual '
                                             "or use 'adaptive'"))
    return issues


# ---- physics factory callbacks ----
def _film_elasticity(properties, parameters):
    """MembraneBase.film_elasticity of a material: (E, nu, thickness or None, where it comes from); None without E."""
    def number(name):
        value = plain_number(properties.get(name), parameters)
        return value if value is not None and math.isfinite(value) else None
    modulus, ratio = number('youngs_modulus'), number(POISSON_ARRAY)
    ratio = number('poisson_ratio') if ratio is None else ratio
    if not modulus or modulus < 0.0 or ratio is None or not -1.0 < ratio <= 0.5:
        return None
    sheet, areal, density = number(SHEET_MODULUS_ARRAY), number('areal_density'), number('rho')
    if sheet and sheet > 0.0:
        return modulus, ratio, sheet / modulus, f'{SHEET_MODULUS_ARRAY} / youngs_modulus'
    if areal and areal > 0.0 and density and density > 0.0:
        return modulus, ratio, areal / density, 'areal_density / rho'
    return modulus, ratio, None, ''


def _create(ctx, physics_spec, values):
    """MembraneFEMPhysics (triangles) or MembraneLinePhysics (1D model) with the 'linear' and 'eigen' runtimes."""
    runtimes = ctx.solvers(physics_spec.name)
    common = {'linear_solver': runtimes.get('linear'), 'eigen_solver': runtimes.get('eigen'),
              'target_frequency': values['target_frequency'], 'discretization': values[DISCRETIZATION_SETTING],
              'dynamics': membrane_dynamics(ctx.spec, physics_spec.name, values)}
    if ctx.domain.grid_kind == TRIANGLE_MESH:
        from .solver_fem import MembraneFEMPhysics
        solver = MembraneFEMPhysics(
            ctx.domain, pml_faces=_pml_faces(values), pml_reflection=values['pml_reflection'],
            pml_frequency=values['pml_frequency'], periodic=tuple(bool(values[f'periodic_{axis}']) for axis in _AXES),
            bloch_k=tuple(float(values[f'bloch_k{axis}']) for axis in _AXES), **common)
        ctx.follow_parameters(physics_spec.settings, values, [f'bloch_k{axis}' for axis in _AXES],
                              lambda *bloch_k: solver.set_bloch_k(bloch_k), solver, f"physics '{physics_spec.name}'")
    else:
        from .solver_line import MembraneLinePhysics
        solver = MembraneLinePhysics(ctx.domain, axial_wavenumber=values['axial_wavenumber'],
                                     tension_before_release=values['tension_before_release'], **common)
    solver.material_masks = [(region.name, region.mask) for region in ctx.material_regions if region.mask is not None]
    solver.film_elasticity = {region.name: found for region in ctx.material_regions
                              if (found := _film_elasticity(region.properties, ctx.parameters)) is not None}
    solver.damping_check = reported_elsewhere()   # the soft ranges of the material params judge negative damping
    return solver


# ---- estimates (CPU) ----
_N_DEVICE_FIELDS = len(STATE_FIELD_NAMES) + len(COUPLED_TENSION_SLOTS)
_HOST_CSR_COPIES = 6       # K, C, M terms, their union, the reduced free block and the coupling block (complex128)
_HOST_VECTORS = 8          # w, loads, solution, fixed values, probes' phasors (complex128 per dof)
# System build recipe (MembraneBase._ready_system, measured by the assembly_seconds counter): on triangles the Lagrange
# terms are counted from the code (definition_helpers.scalar_harmonic_build_items); the line (1D) system and the plate
# terms (bending_fem element and edge blocks) keep host-stream bytes per unit, UNCALIBRATED first guesses (time_check
# 'assembly_seconds' group); cross-check: romero2019 e2c, P2 plate on 302k triangles, ~8 s.
ASSEMBLY_BYTES_PER_COO_ENTRY = 400    # line / plate: quadrature coefficients, local blocks, COO -> CSR
ASSEMBLY_CALLS = 200
PLATE_EDGE_BYTES_PER_POINT_ENTRY = 64   # interior penalty: side derivatives, moments, einsum per Gauss point x entry
PLATE_EDGE_CALLS_PER_CHUNK = 60         # bending_fem evaluation calls per CHUNK_ITEMS edges
_PLATE_EDGE_POINTS = EDGE_DEGREE // 2 + 1   # Gauss points per edge (exact to EDGE_DEGREE)
PENCIL_BYTES_PER_ENTRY = 500          # line: pattern_sum of the terms, HarmonicPencil free / held blocks per stored entry
PORT_SETUP_BYTES_PER_EDGE = 200       # per port / mode projection: port_edges scan of the mesh edges, strip modes
PORT_SETUP_CALLS = 500
# interior penalty edge terms couple both elements of an edge (uncalibrated); these entries also scale a cuDSS factor
# (direct_estimates.cudss_2d_ops; cross-check: romero2019 e2c, plan + factor 5.6 s per frequency at ~600k P2 plate dofs)
BENDING_ENTRY_FACTOR = 2.0
# host SuperLU of a plate (theory): the edge terms reach one element further, so nested-dissection separators are two
# element layers wide: fill x width^2 (solves), flops x width^3 (factor) over the membrane operator of equal unknowns
# (selftest plates: L + U ~4.3 x the membrane's per dof, factor 5-9 x the membrane recipe)
BENDING_SEPARATOR_WIDTH = 2.0
HERMITE_ENTRIES_PER_DOF = 6   # w / w' rows of a Hermite line couple both neighbours' two dofs
PORT_ENTRIES_PER_NODE = 4     # dense DtN block per port ~ (2 sqrt(n_nodes))^2 (uncalibrated)
# plate ports (plate_ports.py): the block holds every P2 dof of the port elements (~2 x the edge dofs, so 4 x the
# entries), and each frequency solves the dense companion pencil of the Hermite strip (2 n ~ 4 x port nodes:
# _plate_port_pencils) plus an LU of the trace matrix; uncalibrated
PLATE_PORT_ENTRY_FACTOR = 4.0
# dense work per port and frequency / (2 n)^3 in real flops: the complex128 companion pencil goes through zggev
# (Hessenberg-triangular reduction + QZ with the transforms accumulated ~66 N^3 complex operations, Golub & Van Loan
# 7.7; eigenvectors included; one complex operation ~4 real flops; 30 N^3 is the eigenvalues-only real count), then
# lu_factor of the traces (8 / 3 x 4), the N-column lu_solve for Z (8) and the Pi^T Z Pi block (k ~ N: 8 x 2); a lower
# bound (QZ does not reach the gemm rate)
PLATE_STRIP_EIG_FLOPS = 4.0 * 66.0
PLATE_STRIP_DTN_FLOPS = 4.0 * 8.0 / 3.0 + 8.0 + 16.0
# film ports (guide_modes.film_modes): a Lagrange strip of n ~ order x sqrt(n_nodes) dofs per port, lossless through
# the real symmetric-definite eigh with vectors (Cholesky + tridiagonal reduction + QR vectors + back transform ~14
# n^3), lossy through the complex eig (as the plate's pencil, at n); uncalibrated
FILM_STRIP_EIG_FLOPS = 14.0
_PORT_STRIP_ITEM = 'port strip modes (per port and frequency)'   # run-time item labels (solve method steps)
# eigenfrequency with ports (port_resonances.py): per kept resonance a host SuperLU of the complex T(omega) (more when
# the residual stalls: at most 1 + MAX_REFACTORIZATIONS) and residual inverse iterations (one solve, K / M products
# and the port blocks each); guesses until calibrated
PORT_RESONANCE_FACTORIZATIONS = 1.5
PORT_RESONANCE_ITERATIONS = 8.0
_PORT_REFINE_FACTOR_ITEM = 'port resonance refinement: host LU of T(omega)'
_PORT_REFINE_SOLVE_ITEM = 'port resonance refinement: residual inverse iterations'


def _port_strip_flops(settings_values, mesh, context) -> float:
    """Dense real flops of one port's strip modes and DtN block at one frequency (estimates; a plate: the mean over its
    ports of _plate_port_pencils cubed; a film: mesh.n_nodes)."""
    if _plate(context):
        pencils = _plate_port_pencils(mesh, context) or [4.0 * math.sqrt(float(mesh.n_nodes))]
        return (PLATE_STRIP_EIG_FLOPS + PLATE_STRIP_DTN_FLOPS) * sum(pencil ** 3 for pencil in pencils) / len(pencils)
    eig = PLATE_STRIP_EIG_FLOPS if context.material_sets(LOSS_ARRAY) else FILM_STRIP_EIG_FLOPS   # a film's guide: T
    size = element_order(settings_values) * math.sqrt(float(mesh.n_nodes))
    return (eig + PLATE_STRIP_DTN_FLOPS) * size ** 3


def _plate(context) -> bool:
    """A selected material sets bending_stiffness (the plate elements). Estimates only: a literal 0 counts as unset
    here, while the solver (MembraneBase.prepare) and validation (_materials_setting) switch on any value."""
    return bool(context.material_sets(BENDING_ARRAY))


def _complex_stiffness(context) -> bool:
    """A loss that makes K complex: loss_factor or bending_loss_factor."""
    return bool(context.material_sets(LOSS_ARRAY) or context.material_sets(BENDING_LOSS_ARRAY))


def _feature_count(context, *types) -> int:
    """Enabled features of these types of the estimated physics (0 without its physics_spec)."""
    physics_spec = getattr(context, 'physics_spec', None)
    return len(_enabled_features(physics_spec, *types)) if physics_spec is not None else 0


_FILM_PROPERTIES = ('tension', 'tension_xx', 'tension_yy', 'areal_density', 'bending_stiffness')


def _film_materials(spec, settings_values=None) -> list:
    """Names of the materials with any of _FILM_PROPERTIES (PhysicsType.solved_materials)."""
    return possible_material_names(spec, lambda properties: any(
        properties.get(name) not in (None, 0) for name in _FILM_PROPERTIES))


def _film_fraction(mesh, context) -> float:
    """Share of a triangle mesh's elements that carry film: an element with none of _FILM_PROPERTIES is a hole, without
    unknowns (a wall object inside the window, the clamped notches of a guide)."""
    return painted_fraction(mesh, _film_materials(context.spec))


def _triangle_dofs(settings_values, mesh, context) -> int:
    """Displacement unknowns on triangles: the Lagrange dofs of the film's share of the mesh."""
    dofs = int(mesh.n_nodes) + (int(mesh.n_edges) if element_order(settings_values) == 2 else 0)
    return max(int(round(dofs * _film_fraction(mesh, context))), 1)


def _deflects_in_plane(mesh, context) -> bool:
    """The matrices hold the in-plane motion too, two unknowns per node beside w (rest_shape.RestExtension): a film on
    triangles that stretches and rests deflected. A time run keeps w alone (its start shape factors the larger one)."""
    return (mesh.kind == TRIANGLE_MESH and not time_domain(context) and bool(rest_features(getattr(context, 'physics_spec', None)))
            and bool(context.material_sets(SHEET_MODULUS_ARRAY)))


def _discretisation(settings_values, mesh, context):
    """_film_discretisation of the matrices of the study: with the in-plane unknowns of a deflected film."""
    dofs, elements, entries, fill, triangles = _film_discretisation(settings_values, mesh, context)
    if _deflects_in_plane(mesh, context):      # three coupled unknowns per node: 9 x the entries
        fill = _film_fill(settings_values, mesh, context, 3 * dofs, components=3)
        return 3 * dofs, elements, 9 * entries, fill, triangles
    return dofs, elements, entries, fill, triangles


def _film_discretisation(settings_values, mesh, context):
    """(unknowns, elements, stored entries, entries of one factor triangle, triangles) of the membrane on its mesh; the
    factor counted on the film's elements (a plate: with its edge terms), a port's dense block on top."""
    order = element_order(settings_values)
    plate = _plate(context)
    if mesh.kind == TRIANGLE_MESH:
        dofs = _triangle_dofs(settings_values, mesh, context)
        entries = lagrange_entries_per_dof(mesh, order) * dofs * (BENDING_ENTRY_FACTOR if plate else 1.0)
        ports = (PORT_ENTRIES_PER_NODE * (PLATE_PORT_ENTRY_FACTOR if plate else 1.0) * int(mesh.n_nodes)
                 * _feature_count(context, 'port'))
        fill = _film_fill(settings_values, mesh, context, dofs, 'penalty' if plate else 'lagrange')
        return dofs, int(mesh.n_elements), int(entries + ports), fill + ports, True
    cells = window_cell_count(mesh)
    if plate:
        dofs = 2 * (cells + 1)
        entries = HERMITE_ENTRIES_PER_DOF * dofs
    else:
        dofs = order * cells + 1
        entries = (2 * order + 1) * dofs                     # banded line operator
    return dofs, cells, entries, entries, False


def _film_fill(settings_values, mesh, context, unknowns, element='lagrange', components=1) -> float:
    """mesh_factor_entries of an operator on the film's triangles."""
    closed = _periodic_axes(settings_values)
    return mesh_factor_entries(mesh, element_order(settings_values), unknowns, components, element,
                               periodic=tuple(axis in closed for axis in _AXES),
                               part=material_part(context.spec, _film_materials(context.spec)))


def _in_plane_factor_bytes(settings_values, mesh, context) -> int:
    """Host bytes of the real in-plane factor of a stretched film on triangles (two unknowns per node, 4 x the stored
    entries)."""
    dofs, _, entries, _, _ = _film_discretisation(settings_values, mesh, context)
    return superlu_host_bytes(_film_fill(settings_values, mesh, context, 2 * dofs, components=2), 2 * dofs,
                              4 * entries, complex_values=False)


def _requested_resonances(context) -> int:
    """n_resonances of the model's study (1 when it does not resolve or is absent)."""
    return int(_study_values(context.spec, context.registry, context.parameters).get('n_resonances') or 1)


def _shown_items(settings_values, mesh, context) -> list:
    """Host items of the output fields a run on triangles keeps and samples (shown_field_items), for the states its
    study stores: the kept modes, the frequencies or the snapshots."""
    study, values = context.spec.study.type, _study_values(context.spec, context.registry, context.parameters)
    states = 1
    if values and study == EIGENFREQUENCY_STUDY:
        states = _requested_resonances(context)
        if values.get('search') == 'targets':
            states *= max(len(values.get('target_frequencies') or ()), 1)
        elif values.get('search') == 'band':
            states = int(values.get('max_resonances') or states)
    elif values and study == FREQUENCY_RESPONSE_STUDY and values.get('snapshots', 'all') == 'all':
        states = len(study_frequencies(values)) or int(values['n_frequencies'])
    elif values and time_domain(context):
        interval = float(values.get('output_interval') or 0.0)
        states = (math.ceil(float(values.get('duration') or 0.0) / interval) + 1 if interval > 0.0
                  else int(values.get('n_snapshots') or 1))
    order = 2 if _plate(context) else element_order(settings_values)
    return shown_field_items(context, mesh, order, states)


def _viscous(context) -> bool:
    """A selected material sets rayleigh_alpha or rayleigh_beta (the damping term C of the pencil; eigenfrequency:
    the damped quadratic solve on 2 n rows)."""
    return bool(context.material_sets(ALPHA_ARRAY) or context.material_sets(BETA_ARRAY))


def _complex_pencil(settings_values, context) -> bool:
    """A PML, a loss factor, a Bloch phase, viscous damping (the factor K + j sigma C - sigma^2 M) or ports in an
    eigenfrequency study (the port terms frozen at the target: complex once a port mode propagates there) make the
    eigen solve's factor complex."""
    bloch = any(_bloch_wavenumber(settings_values, axis) != 0.0 for axis in _periodic_axes(settings_values))
    ports = context.spec.study.type == EIGENFREQUENCY_STUDY and bool(_feature_count(context, 'port'))
    return (bool(_pml_faces(settings_values)) or bloch or ports or _complex_stiffness(context)
            or _viscous(context))


def _response_term_bytes(settings_values, context) -> tuple:
    """Value bytes of fem.harmonic's frequency_response pencil terms (K, M, + C with rayleigh damping) in their own
    dtype: K complex with a loss factor or a PML stretch, M and C only with a PML."""
    pml = bool(_pml_faces(settings_values))
    terms = (COMPLEX128_BYTES if pml or _complex_stiffness(context) else 8, COMPLEX128_BYTES if pml else 8)
    return terms + ((COMPLEX128_BYTES if pml else 8,) if _viscous(context) else ())


def _complex_response(settings_values, context) -> bool:
    """frequency_response: the factor of a DevicePencil / HostPencil (cuDSS, MUMPS, PARDISO) is complex only with a
    complex term (_response_term_bytes) or a port (complex DtN values added per frequency); else real, the complex rhs
    solved as its two real parts (host SuperLU always factors the complex copy pencil.reduced(omega))."""
    return (max(_response_term_bytes(settings_values, context)) > 8 or bool(_feature_count(context, 'port'))
            or _viscous(context))   # j omega C


def _eigen_tolerance(context) -> float:
    """tolerance of the resolved 'eigen' solver (0 = machine precision; also without one)."""
    resolved = (context.solvers or {}).get('eigen')
    return 0.0 if resolved is None else float(resolved.values.get('tolerance', 0.0) or 0.0)


def _cudss_factor(settings_values, context):
    """(back end / factorization name, value bytes) of the cuDSS factor the study uses (a driven
    study: the 'linear' back end, eigenfrequency: the 'eigen' factorization), None for a host SuperLU factor."""
    study = context.spec.study.type
    if study in _DRIVEN_STUDIES:
        back_end = resolved_back_end(context.solvers)
        if back_end not in CUDSS_BACK_ENDS:
            return None
        return back_end, COMPLEX128_BYTES if _complex_response(settings_values, context) else 8
    if study == EIGENFREQUENCY_STUDY:
        factorization = eigen_factorization(context.solvers)
        if factorization not in CUDSS_FACTORIZATIONS:
            return None
        return factorization, COMPLEX128_BYTES if _complex_pencil(settings_values, context) else 8
    return None


def _host_direct_factor(context, dofs=None):
    """The MUMPS / PARDISO back end (host_direct.HOST_DIRECT_BACK_ENDS) of the factor the study uses
    (frequency_response: the 'linear' back end, eigenfrequency: the 'eigen' factorization, an 'auto' as the run decides
    it for `dofs` unknowns), else None."""
    study = context.spec.study.type
    if study in _DRIVEN_STUDIES:
        return host_direct_back_end(context.solvers) if dofs is None else linear_host_direct_at(context, dofs)
    if study == EIGENFREQUENCY_STUDY:
        name = eigen_factorization(context.solvers, dofs)
        return name if name in HOST_DIRECT_BACK_ENDS else None
    return None


def _memory_estimate(settings_values, mesh, context):
    """Per-element state and coupled slots on the device, a cuDSS factor's pool items (frequency_response: kept;
    eigenfrequency: transient per solve) and the factor outside the pool; host factor / pencil / basis items (a
    MUMPS / PARDISO factor: _host_direct_factor)."""
    settings_values = bloch_memory_settings(settings_values, context)
    dofs, elements, entries, fill, triangles = _discretisation(settings_values, mesh, context)
    plate = _plate(context)
    if triangles:
        local = 12 if plate else (6 if element_order(settings_values) == 2 else 3)
    else:
        local = 4 if plate else element_order(settings_values) + 1
    shown = _shown_items(settings_values, mesh, context) if triangles else []
    if time_domain(context):   # definition_transient: real K, C, M, one effective factor, the step vectors
        if triangles and starts_from_rest_shape(context):   # three coupled unknowns per node of a film that stretches
            parts = 3 if context.material_sets(SHEET_MODULUS_ARRAY) else 1
            start = fill if parts == 1 else _film_fill(settings_values, mesh, context, parts * dofs, components=parts)
            shown = [*shown, ('static equilibrium at the start: real factor and its matrices',
                              superlu_host_bytes(start, parts * dofs, parts ** 2 * entries, complex_values=False)
                              + 2 * FLOAT64_CSR_ENTRY_BYTES * parts ** 2 * entries)]
        return transient_memory(
            dofs, entries, superlu_host_bytes(fill, dofs, entries, complex_values=False),
            triangles and resolved_back_end(context.solvers) in CUDSS_BACK_ENDS,
            ((f'element state and coupled slots ({_N_DEVICE_FIELDS} x float32)',
              _N_DEVICE_FIELDS * FLOAT32_BYTES * elements),),
            (('pencil CSR copies (complex128)', _HOST_CSR_COPIES * COMPLEX128_CSR_ENTRY_BYTES * entries),
             ('dof vectors (complex128)', _HOST_VECTORS * COMPLEX128_BYTES * dofs),
             ('assembly COO (transient, complex128)', 3 * COMPLEX128_BYTES * local * local * elements), *shown), (),
            stretches=context.material_sets(SHEET_MODULUS_ARRAY), triangles=triangles,
            in_plane_factor=_in_plane_factor_bytes(settings_values, mesh, context) if triangles else 0)
    cudss = _cudss_factor(settings_values, context)
    study = context.spec.study.type
    complex_pencil = _complex_pencil(settings_values, context)
    role = 'eigen' if study == EIGENFREQUENCY_STUDY else 'linear'   # the job holding the factor and its copies
    run_items, eigen_items, factors = [], [], ()
    # labels by solve step: the factor and the job's copies, one solve's / operator application's vectors, the job's
    # pencil copies (frequency_response), the eigen basis, the port resonance refinement (eigenfrequency with ports)
    names = {'factor': [], 'solve': [], 'pencil': [], 'basis': [], 'ports': [], 'scattering': []}
    host_direct = _host_direct_factor(context, dofs) if triangles and cudss is None else None
    if host_direct is not None:   # MUMPS / PARDISO LDL^T
        label = factor_label(host_direct)
        complex_values = (_complex_response(settings_values, context) if study in _DRIVEN_STUDIES
                          else complex_pencil)
        # S5c mirror (factorization_for): a small *_mixed eigen pencil factors in double
        mixed = host_direct_precision(host_direct) == 'mixed' and not (
            study == EIGENFREQUENCY_STUDY and dofs < MIXED_EIGEN_MIN_UNKNOWNS)
        scaled = host_direct if mixed else double_of(host_direct)
        library_bytes = host_counted_lu_bytes(fill, dofs)
        if not complex_values:   # superlu_bytes_scale scales float64 L + U then
            library_bytes *= FLOAT64_CSR_ENTRY_BYTES / COMPLEX128_CSR_ENTRY_BYTES
        host_items = [(solver_item(role, f'{label} LDL^T factor (counted fill)'),
                       int(library_bytes * superlu_bytes_scale(scaled, symmetric=True, complex_values=complex_values))),
                      (solver_item(role, f'{label} solver copies (equilibrated operator, row scale; mixed: GMRES '
                                         'vectors)'),
                       solver_host_bytes(dofs, entries, complex_values=complex_values, mixed=mixed, symmetric=True,
                                         library=scaled))]
        names['factor'] += [label for label, _ in host_items]
        if study in _DRIVEN_STUDIES:   # fem.harmonic's sparse_direct.HostPencil: K, M in their own dtype
            host_items.append((solver_item(role, f'{label} host pencil terms (K, M values on the free pattern)'),
                               sum(_response_term_bytes(settings_values, context)) * entries))
            names['pencil'].append(host_items[-1][0])
    elif cudss is None:
        # a real pencil of the eigen solve keeps a real factor; fem.harmonic factors a complex copy per frequency
        real = study == ELECTROSTATIC_PULL_IN_STUDY or (study == EIGENFREQUENCY_STUDY and not complex_pencil)
        host_items = [(solver_item(role, f"{'real' if real else 'complex'} factor L + U"),
                       superlu_host_bytes(fill, dofs, entries, complex_values=not real))]
        names['factor'].append(host_items[0][0])
    else:   # cudss_factor.CudssFactorization (LDL^T): rhs / equilibration / solution vectors
        name, value_bytes = cudss
        # S5c (ArpackShiftInvertSolver.factorization_for): a small cudss_mixed pencil factors in double, host route
        switched = study == EIGENFREQUENCY_STUDY and name == 'cudss_mixed' and dofs < MIXED_EIGEN_MIN_UNKNOWNS
        mixed = name == 'cudss_mixed' and not switched
        # a real frequency_response factor solves the complex rhs as its two real parts: complex-sized vectors
        solve_bytes = COMPLEX128_BYTES if study in _DRIVEN_STUDIES else value_bytes
        solve_vectors = (solver_item(role, 'cuDSS rhs buffer, row scale and one solve\'s vectors (mixed: the GMRES '
                                           'basis)'),
                         solve_buffer_bytes(dofs, solve_bytes, mixed) + solve_peak_bytes(dofs, solve_bytes, mixed))
        factors = ((solver_item(role, 'cuDSS factor'), dofs, entries, value_bytes, 2, mixed),)
        names['factor'].append(factors[0][0])
        names['solve'].append(solve_vectors[0])
        if study in _DRIVEN_STUDIES:
            # fem.harmonic keeps K, M in their own dtype (_response_term_bytes) as a DevicePencil whose maps /
            # transients hold the factor's planned values (no CSR copies on top: membrane_guide_pml measured) and a
            # direct solve's solution (R6)
            run_items = [solve_vectors,
                         (solver_item(role, 'device pencil terms, index maps and per-frequency transients'),
                          device_pencil_bytes(entries, _response_term_bytes(settings_values, context),
                                              symmetric=True)),
                         ('kept device solution (complex128 + int32 ids per full dof)',
                          KEPT_SOLUTION_BYTES_PER_DOF * dofs)]
            names['pencil'].append(run_items[1][0])
        elif not complex_pencil and not switched and entries >= DEVICE_PENCIL_MIN_ENTRIES:
            # eigsh_shifted's ShiftPencil: K, M as a lower-stored DevicePencil, M products on the device
            eigen_items = [solve_vectors,
                           (solver_item(role, 'eigen DevicePencil terms, index maps and refresh transients'),
                            device_pencil_bytes(entries, (value_bytes, value_bytes), symmetric=True)),
                           # ShiftPencil.device_mass (device_matrix: float64 lower triangle + diagonal; the pencil's
                           # entries, an upper bound of M's), its product vectors and the solve input
                           (solver_item(role, 'eigen device mass product (device_matrix, vectors)'),
                            device_matrix_bytes(dofs, entries, symmetric=True, real=True)
                            + device_product_bytes(dofs, symmetric=True, real=True, complex_operand=False)
                            + value_bytes * dofs)]
            names['factor'].append(eigen_items[1][0])
            names['solve'].append(eigen_items[2][0])
        else:   # a factor of the host K - sigma M (eigen_solver.factorize_host): its CSR copies in the pool
            eigen_items = [solve_vectors,
                           (solver_item(role, 'cuDSS lower-triangle CSR copies'),
                            operator_copy_bytes(dofs, entries, value_bytes, mixed=mixed))]
            names['factor'].append(eigen_items[1][0])
        host_items = [(solver_item(role, 'cuDSS host equilibration and symmetry-check copies (transient)'),
                       2 * COMPLEX128_CSR_ENTRY_BYTES * entries)]
        names['factor'].append(host_items[0][0])
        if study == EIGENFREQUENCY_STUDY:
            host_items.append((solver_item(role, 'eigen shift pencil term values and diagonals'),
                               2 * value_bytes * (entries + dofs)))
            names['factor'].append(host_items[-1][0])
    assembled = [('pencil CSR copies (complex128)', _HOST_CSR_COPIES * COMPLEX128_CSR_ENTRY_BYTES * entries),
                 ('dof vectors (complex128)', _HOST_VECTORS * COMPLEX128_BYTES * dofs)]
    # freed before the first factor (a cuDSS factor is not on the host; a reused build assembles again beside the old)
    host_factor = 0 if cudss is not None or reused_sweep(context.spec) else host_items[0][1]
    assembly = ('assembly COO (transient, complex128), beyond the factor that follows',
                phase_before_items(3 * COMPLEX128_BYTES * local * local * elements, host_factor))
    host_items += [*assembled, assembly, *shown]
    if _periodic_axes(settings_values):
        assembled.append(('Bloch prolongation and reduced pencil (complex128)',
                          3 * COMPLEX128_CSR_ENTRY_BYTES * entries))
        host_items.append(assembled[-1])
    if (plate and study == EIGENFREQUENCY_STUDY and context.material_sets(BENDING_LOSS_ARRAY)
            and reused_sweep(context.spec)):
        assembled.append(('bending form of the dilution factors, kept over a reused sweep',
                          FLOAT64_CSR_ENTRY_BYTES * entries))
        host_items.append(assembled[-1])
    search = None
    if study == EIGENFREQUENCY_STUDY:
        wanted = 2 * _requested_resonances(context) + 4
        basis = arnoldi_basis_size(wanted, dofs)
        bloch = any(_bloch_wavenumber(settings_values, axis) != 0.0 for axis in _periodic_axes(settings_values))
        # a complex pencil runs eigs: on the gpu its device Krylov-Schur basis (freed with the solve); a real one eigsh
        # fem.harmonic_resonances on a cuDSS complex symmetric LDL^T: complex64 rows at an eigen tolerance >=
        # SINGLE_BASIS_MIN_TOLERANCE (Rayleigh-polished); a Bloch phase (the general pencil) keeps complex128
        from ...solvers.arpack_shift_invert import SINGLE_BASIS_MIN_TOLERANCE
        single = cudss is not None and not bloch and _eigen_tolerance(context) >= SINGLE_BASIS_MIN_TOLERANCE
        if _viscous(context):   # harmonic_resonances.solve_damped_resonances: a host search of 2 n complex rows
            basis = arnoldi_basis_size(wanted, 2 * dofs)
            on_device, basis_bytes = arnoldi_basis_bytes(2 * dofs, basis, 'cpu')
        else:
            if not complex_pencil:   # float64 rows, or the Ritz vectors beside them
                basis = eigen_search_rows(context.solvers, wanted, dofs, kind='self-adjoint')
            on_device, basis_bytes = ((False, 0) if not complex_pencil
                                      else arnoldi_basis_bytes(dofs, basis, solver_backend(context.spec),
                                                               device_matvec=cudss is not None, single_basis=single))
            if not on_device:
                if complex_pencil:
                    basis = eigen_search_rows(context.solvers, wanted, dofs, kind='complex symmetric')
                basis_bytes = basis * COMPLEX128_BYTES * dofs
        if on_device:
            # and the device M of its matvec (device_matrix: float64 unless a PML / Bloch phase makes it complex, its
            # lower triangle unless a Bloch reduction makes the pencil general)
            row_type = 'complex64' if single else 'complex128'
            eigen_items.append((solver_item(role, f'device Krylov-Schur basis ({basis + 1} {row_type} rows + work '
                                                  'vectors)'), basis_bytes))
            names['basis'].append(eigen_items[-1][0])
            if cudss is not None:
                real_mass = not (bloch or _pml_faces(settings_values))
                eigen_items.append((solver_item(role, 'eigen device mass of the Krylov-Schur matvec and its product '
                                                      'vectors'),
                                    device_matrix_bytes(dofs, entries, symmetric=not bloch, real=real_mass)
                                    + device_product_bytes(dofs, symmetric=not bloch, real=real_mass)))
                names['solve'].append(eigen_items[-1][0])
        else:
            host_items.append((solver_item(role, 'basis of the search (complex128)'), basis_bytes))
            names['basis'].append(host_items[-1][0])
        search = {'n_wanted': wanted, 'n_basis': basis, 'basis_on_device': on_device}
        if triangles and _feature_count(context, 'port'):
            # port_resonances._refine: the physics' own host SuperLU of the complex T(omega) (the seed factor is
            # released before) and T's CSR
            host_items.append(('port resonance refinement: host SuperLU of T(omega) and its CSR (complex128)',
                               superlu_host_bytes(fill, dofs, entries) + COMPLEX128_CSR_ENTRY_BYTES * entries))
            names['ports'].append(host_items[-1][0])
    eigen = study == EIGENFREQUENCY_STUDY
    rises = triangles and eigen and _rise_known(context)
    judged = triangles and context.material_sets(BENDING_LOSS_ARRAY) and (eigen or study == FREQUENCY_RESPONSE_STUDY)
    if rises or judged:
        checked = judge_bytes(dofs, entries, elements)   # eigenfrequency: after the solve, its factor released
        if rises:   # _judge_frequencies: the COO blocks and their joined copy, the form and its free block
            checked = max(checked, 2 * (FLOAT64_BYTES + 2 * INT32_BYTES) * local * local * elements
                          + 2 * FLOAT64_CSR_ENTRY_BYTES * entries)
        host_items.append(('check of the bending (curvatures or its form, K, M, vectors), beyond the factor before it',
                           phase_before_items(checked, host_factor) if eigen else checked))
    if study == NONLINEAR_VIBRATION_STUDY:
        host_items.extend(steady_state_memory(context, dofs, entries, _film_discretisation(settings_values, mesh, context)[0]))
    resting = bool(rest_features(getattr(context, 'physics_spec', None)))
    if resting:
        host_items.append(('rest shape: static film and the terms it adds (float64 CSR, 4 x)',
                           4 * FLOAT64_CSR_ENTRY_BYTES * entries))
        if study == NONLINEAR_VIBRATION_STUDY:      # steady_states._BiasedRun: beside the factor at the drive frequency
            host_items += [(solver_item(role, 'static factor of the film at rest (real)'),
                            superlu_host_bytes(fill, dofs, entries, complex_values=False)),
                           (solver_item(role, 'factor at twice the drive frequency (complex128)'),
                            superlu_host_bytes(fill, dofs, entries))]
            if _deflects_in_plane(mesh, context):
                host_items.append((solver_item(role, 'in-plane factor of the matrices at rest (complex128)'),
                                   2 * _in_plane_factor_bytes(settings_values, mesh, context)))
        if eigen:      # RestShape.duffing: beside the factor at twice the frequency (as the shift factor)
            host_items.append((solver_item(role, 'static factor of the film at rest (real)'),
                               superlu_host_bytes(fill, dofs, entries, complex_values=False)))
    stretches = ((resting or study in (EIGENFREQUENCY_STUDY, NONLINEAR_VIBRATION_STUDY))
                 and context.material_sets(SHEET_MODULUS_ARRAY))
    film_dofs, _, film_entries, _, _ = _film_discretisation(settings_values, mesh, context)
    if stretches:   # duffing_rows: after the solve (its shift factor released), kept operators, one in-plane factor
        host_items.append((STRETCHING_OPERATORS, stretching_operator_bytes(film_dofs, triangles)))
        if triangles and cudss is None:
            host_items.append((solver_item(role, STRETCHING_FACTOR),
                               _in_plane_factor_bytes(settings_values, mesh, context)))
        elif triangles:
            factors += ((solver_item(role, 'in-plane cuDSS factor of the stretched film (real)'), 2 * film_dofs,
                         4 * film_entries, 8, 2, False),)
    if triangles and study == FREQUENCY_RESPONSE_STUDY:
        scattering = sparameter_host_items(context, dofs)
        host_items.extend(scattering)
        names['scattering'] = [label for label, _ in scattering]
    reduced = reduced_sweep_memory_items(context, dofs, entries)   # basis, adjoint copies, sketch (+ modal basis)
    host_items.extend(reduced)
    if triangles and solver_backend(context.spec) == 'gpu':
        # MembraneFEMPhysics._publish, kept from the first publish: int32 element dofs of the full Lagrange map (P2
        # with a plate), the solved-element mask, the float64 centroid basis (its per-publish gather is not at the peak)
        nodes = 6 if plate or element_order(settings_values) == 2 else 3
        run_items.append(('device publish maps (int32 element dofs, solved mask, centroid basis)',
                          (4 * nodes + 1) * elements + 8 * nodes))
    job_items = set(names['solve'] + names['pencil'])   # the shown fields: the run items the job does not hold
    names.update(assembled=[label for label, _ in assembled], assembly=assembly[0],
                 shown=[label for label, _ in (*shown, *run_items) if label not in job_items],
                 reduced=[label for label, _ in reduced[:3]], modes=[label for label, _ in reduced[3:]])
    method = (_eigen_method(settings_values, mesh, context, names, search) if search is not None
              else _response_method(settings_values, mesh, context, names) if study == FREQUENCY_RESPONSE_STUDY
              else None)
    # fem.harmonic_resonances releases the shift factor after each solve (a search: its inertia factor too)
    return MemoryEstimate.from_items(
        ((f'element state and coupled slots ({_N_DEVICE_FIELDS} x float32)', _N_DEVICE_FIELDS * FLOAT32_BYTES
          * elements),), host_items=tuple(host_items), run_items=tuple(run_items),
        transient_items=tuple((EIGEN_SOLVE_PHASE, label, size) for label, size in eigen_items),
        **cudss_external(factors, one_at_a_time=stretches and study == EIGENFREQUENCY_STUDY),
        methods=() if method is None else (method,))


# ---- teaching fields of the solve flow (core.solve_method TeX subset): the equation of solver_common's header, the
# Galerkin matrices of solver_fem / solver_line, the C0 interior penalty of bending_fem ----
_LOSSY = r'\left( 1 + \mathrm{j} \eta \right)'
_MEMBRANE_SYMBOLS = (('w', 'out-of-plane displacement (complex amplitude of exp(j omega t))'),
                     ('T', 'tension of the film [N/m] (stress times thickness; a coupled solid can add to it)'),
                     (r'\rho_{s}', 'mass per area [kg/m^2]'),
                     (r'\eta', 'loss factor (a bending loss factor adds to it in the bending term, or as edge terms of a '
                               'film)'),
                     (r'\omega', 'angular frequency, 2 pi f'), ('p', 'pressure on the film [Pa]'))
_BENDING_SYMBOLS = (('D', 'bending stiffness of a plate, E h^3 / 12 (1 - nu^2)'),)


def _membrane_teaching(mesh, plate) -> dict:
    """SolveMethod equation / symbols / diagram of the membrane on `mesh` (a plate: with bending)."""
    if mesh.kind == TRIANGLE_MESH:
        bending = r'D ' + _LOSSY + r' \nabla^{4} w - ' if plate else '-'
        equation = (bending + r'\nabla \cdot \left( \mathbf{T} ' + _LOSSY + r' \nabla w \right) - \rho_{s} \omega^{2} '
                              r'w = p')
        symbols = ((_MEMBRANE_SYMBOLS[0], (r'\mathbf{T}', 'tension of the film [N/m], a 2 x 2 tensor (T_xx, T_yy, '
                                                         'T_xy: stress times thickness; a coupled solid can add to '
                                                         'it)'))
                   + _MEMBRANE_SYMBOLS[2:] + (_BENDING_SYMBOLS if plate else ()))
    else:   # solver_line's header: a strip, or a guide along y with the axial wavenumber k_y
        bending = (r'D ' + _LOSSY + r' \left( \frac{d^{4} w}{dx^{4}} - 2 k_{y}^{2} \frac{d^{2} w}{dx^{2}} + '
                   r'k_{y}^{4} w \right) - ' if plate else '-')
        equation = (bending + r'\frac{d}{dx} \left( T_{xx} ' + _LOSSY + r' \frac{dw}{dx} \right) + T_{yy} ' + _LOSSY
                    + r' k_{y}^{2} w - \rho_{s} \omega^{2} w = p')
        symbols = ((_MEMBRANE_SYMBOLS[0], (r'T_{xx}, T_{yy}', 'tension of the film along and across the line [N/m]'))
                   + _MEMBRANE_SYMBOLS[2:] + (_BENDING_SYMBOLS if plate else ())
                   + (('x', 'position along the line'),
                      ('k_{y}', 'axial wavenumber of a guide along y, w ~ exp(-j k_y y) (the setting; 0 = a strip '
                                'uniform along y)')))
    params = ','.join(item for item, wanted in (('bending=1', plate), ('line=1', mesh.kind != TRIANGLE_MESH))
                      if wanted)
    return dict(equation=equation, symbols=symbols, diagram='membrane_drum' + (f':{params}' if params else ''))


def _assemble_teaching(settings_values, mesh, plate) -> dict:
    """Teaching fields of the membrane's assemble step: the stiffness and mass matrices of its elements."""
    if mesh.kind == TRIANGLE_MESH:
        tension = (r'K_{ij} &= \int_{\Omega} ' + _LOSSY + r' \nabla \varphi_{i} \cdot \mathbf{T} \nabla \varphi_{j} \, '
                   r'dA')
        mass = r'M_{ij} &= \int_{\Omega} \rho_{s} \varphi_{i} \varphi_{j} \, dA'
        order = 2 if plate else element_order(settings_values)
        symbols = ((r'\varphi_{i}', 'shape function of node i: ' + ('quadratic on each triangle (corner and edge '
                                                                    'nodes)' if order == 2 else 'linear on each '
                                                                    'triangle (corner nodes)')),
                   ('K_{ij}, M_{ij}', 'stiffness and mass matrices, nonzero only for nodes of one triangle'))
        diagram = 'fem_p2' if order == 2 else 'fem_p1'
        if plate:
            tension += (r' + \sum_{K} \int_{K} \mathbf{M}\left( \varphi_{j} \right) \cdot \mathbf{H}\left( \varphi_{i} '
                        r'\right) dA \\ &- \sum_{e} \int_{e} \left( \bar{M}_{nn}\left( \varphi_{j} \right) \left[ '
                        r'\frac{\partial \varphi_{i}}{\partial n} \right] + \bar{M}_{nn}\left( \varphi_{i} \right) '
                        r'\left[ \frac{\partial \varphi_{j}}{\partial n} \right] \right) ds + \sum_{e} \sigma_{e} '
                        r'\int_{e} \left[ \frac{\partial \varphi_{i}}{\partial n} \right] \left[ \frac{\partial '
                        r'\varphi_{j}}{\partial n} \right] ds')
            symbols += ((r'\mathbf{H}', 'second derivatives (Hessian) of a shape function inside triangle K'),
                        (r'\mathbf{M}', 'bending moments, D (1 + j eta) [(1 - nu) H + nu (trace H) I]'),
                        (r'\left[ \frac{\partial \varphi}{\partial n} \right]', 'jump of the slope across edge e: '
                                                                               'the quadratic triangles leave it '
                                                                               'free. A clamped edge takes the same '
                                                                               'terms with its one-sided slope, so '
                                                                               'dw/dn = 0 holds weakly (Nitsche)'),
                        (r'\bar{M}_{nn}', 'mean bending moment across the edge'),
                        (r'\sigma_{e}', f'penalty: a stiff spring against a slope jump, {PLATE_PENALTY:g} D / '
                                        '(height of the triangle at the edge)'))
            diagram = 'fem_p2'
        return dict(equation=tension + r' \\ ' + mass, symbols=symbols, diagram=diagram)
    stiffness = (r"K_{ij} &= \int " + _LOSSY + r" \left( T_{xx} \varphi_{i}' \varphi_{j}' + T_{yy} k_{y}^{2} "
                 r"\varphi_{i} \varphi_{j} \right) dx")
    symbols = ()
    if plate:   # solver_line's plate energy, its Poisson coupling kept
        stiffness += (r" \\ &+ \int D " + _LOSSY + r" \left( \varphi_{i}'' \varphi_{j}'' + 2 \left( 1 - \nu \right) "
                      r"k_{y}^{2} \varphi_{i}' \varphi_{j}' + k_{y}^{4} \varphi_{i} \varphi_{j} - \nu k_{y}^{2} \left( "
                      r"\varphi_{i} \varphi_{j}'' + \varphi_{i}'' \varphi_{j} \right) \right) dx")
        shapes = 'cubic on each cell, with the displacement and the slope at each end (Hermite)'
        symbols = ((r'\nu', "the plate's Poisson ratio"),)
    else:
        shapes = ('quadratic on each cell (ends and middle)' if element_order(settings_values) == 2
                  else 'linear on each cell')
    return dict(equation=stiffness + r' \\ M_{ij} &= \int \rho_{s} \varphi_{i} \varphi_{j} \, dx',
                symbols=((r'\varphi_{i}', f'shape function i: {shapes}'),
                         (r"\varphi', \varphi''", 'first and second derivatives along the line'),
                         ('K_{ij}, M_{ij}', 'stiffness and mass matrices, nonzero only for neighbouring cells'))
                + symbols)


def _pencil_teaching(asked, lowest) -> dict:
    """Teaching fields of the eigen 'transform' step (asked: the search in words; lowest: the shift is 0)."""
    return dict(equation=(r'\mathbf{K} \mathbf{w} &= \omega^{2} \mathbf{M} \mathbf{w} \\ \left( \mathbf{K} - s '
                          r'\mathbf{M} \right)^{-1} \mathbf{M} \mathbf{w} &= \frac{1}{\omega^{2} - s} \mathbf{w}'),
                symbols=((r'\mathbf{K}, \mathbf{M}', 'stiffness and mass matrices of the previous step'),
                         (r'\mathbf{w}', 'resonance shape: the displacement of every node'),
                         ('s', f'the shift, (2 pi f)^2 at a target frequency f, 0 for the lowest ({asked})'),
                         (r'\frac{1}{\omega^{2} - s}', 'largest for the resonances nearest the shift: the iteration '
                                                     'finds those first')),
                diagram='eigen_spectrum:symbols=stiffness_mass' + (',target=lowest' if lowest else ''))


_HARMONIC_FIELD = r'w\left( t \right) = \mathrm{Re} \left[ \hat{w} \, \mathrm{e}^{\mathrm{j} \omega t} \right]'
_HARMONIC_SYMBOLS = ((r'\hat{w}', 'the solved complex amplitude: its size and its phase against the drive'),
                     (r'\omega', 'angular frequency, 2 pi f'))


def _combine_teaching(ports) -> dict:
    """Teaching fields of the frequency response's 'combine' step (ports: their frequency-dependent boundary terms)."""
    port = r' + \mathbf{P}\left( \omega \right)' if ports else ''
    symbols = ((r'\mathbf{K}, \mathbf{M}', 'stiffness (complex with a loss factor) and mass matrices'),
               (r'\hat{\mathbf{w}}, \hat{\mathbf{p}}', 'complex amplitudes of the displacement and of the load'),
               (r'\omega', 'angular frequency of the drive, 2 pi f'))
    if ports:
        symbols += ((r'\mathbf{P}\left( \omega \right)', 'the port terms: outgoing guide modes of each port face'),)
    return dict(equation=(r'\left( \mathbf{K} - \omega^{2} \mathbf{M}' + port + r' \right) \hat{\mathbf{w}} = '
                          r'\hat{\mathbf{p}}'),
                symbols=symbols, diagram='frequency_sweep')


def _port_teaching(plate_ports) -> dict:
    """Teaching fields of the 'ports' step: the exact strip Dirichlet-to-Neumann term of guide_modes.py's header (a
    plate face: plate_ports.PlatePort's strip adds the slope traces and the bending terms, same form)."""
    symbols = ((r's, d', 'position along the port face from its first wall, and distance beyond the face'),
               (r'\psi_{n}', 'profile of guide mode n across the face, from a thin strip of the film across the port '
                             'with the tension and density of each edge (a uniform film between clamped walls: sin n '
                             'pi s / W)'),
               (r'\beta_{n}', 'propagation constant of mode n (outgoing or decaying)'),
               (r'T_{nn}, T_{ss}', 'tension (with the loss factor) across and along the face'),
               (r'v', 'any test profile across the strip'),
               (r'\mathbf{V}, \mathbf{R}', 'the values of every strip mode on the strip, and the edge forces they '
                                          'carry (columns j beta_n times the T_nn-weighted profile)'),
               (r'\mathbf{L}', 'the displacement unknowns on the face, carried over to the strip'),
               (r'\mathbf{P}\left( \omega \right)', 'the guide outside, folded exactly into the matrix: an outgoing '
                                                    'wave meets no reflection'),
               (r'A, m, \hat{\mathbf{p}}_{\text{in}}', 'amplitude and number of an incident mode, and the load it '
                                                      'adds'),
               (r'a_{n}, b_{n}, P_{n}', 'amplitude of mode n on the face, its outgoing part and power (the port '
                                       'results)'))
    if plate_ports:
        symbols += ((r'\psi_{n}, \beta_{n}', 'with bending: a plate strip, with the slope across the face as a second '
                                            'trace and twice as many modes; the terms keep this form'),)
    return dict(equation=(r'w &= \sum_{n} a_{n} \psi_{n}\left( s \right) \mathrm{e}^{-\mathrm{j} \beta_{n} d}, \quad '
                          r"\int T_{ss} \psi_{n}' v' - \rho_{s} \omega^{2} \psi_{n} v \, ds + "
                          r'\beta_{n}^{2} \int T_{nn} \psi_{n} v \, ds = 0 \\ \mathbf{P}\left( \omega \right) &= '
                          r'\mathbf{L}^{T} \mathbf{R} \mathbf{V}^{-1} \mathbf{L}, \quad \hat{\mathbf{p}}_{\text{in}} = '
                          r'2 \mathrm{j} \beta_{m} A \, \mathbf{L}^{T} \int T_{nn} \psi_{m} \varphi \, ds \\ P_{n} &= '
                          r'\frac{\omega}{2} \mathrm{Re}\left( \beta_{n} \int T_{nn} \left| \psi_{n} \right|^{2} ds '
                          r'\right) \left| b_{n} \right|^{2}, \quad b_{n} = a_{n} - A \delta_{nm}'),
                symbols=symbols + ((r'\varphi', 'the strip shape functions'),))


def _element_text(settings_values, mesh, context) -> str:
    """The membrane's elements in the user's words ('quadratic triangles', 'line cells')."""
    if mesh.kind != TRIANGLE_MESH:
        return 'line cells'
    return f"{'quadratic' if element_order(settings_values) == 2 else 'linear'} triangles"


def _assemble_step(settings_values, mesh, context, names, when) -> MethodStep:
    """The study's system build (MembraneBase._ready_system at the first solve, timed by _build_items) over
    _memory_estimate's labels; when = when it runs ('At the first frequency')."""
    dofs, _, entries, _, _ = _discretisation(settings_values, mesh, context)
    periodic = bool(_periodic_axes(settings_values))
    stiffness = 'the tension and bending stiffness' if _plate(context) else 'the tension'
    return MethodStep(
        'assemble', 'Turn the equations into matrices (finite elements)',
        f'{when}, the {_element_text(settings_values, mesh, context)} link each of the {dofs:,} displacement unknowns '
        f'to its neighbours (about {entries / max(dofs, 1):.0f} entries per row): a stiffness matrix from {stiffness}, '
        'a mass matrix from the areal density.'
        + (' The periodic faces fold them onto one cell with the Bloch phase.' if periodic else ''),
        terms=('galerkin_elements',) + (('bloch',) if periodic else ())
        + (('interior_penalty',) if _plate(context) and mesh.kind == TRIANGLE_MESH else ()),
        creates=(HeldObject(names['assembly'], until='assemble'), *names['assembled']),
        work=tuple(item.label for item in _build_items(settings_values, mesh, context, float(entries))),
        **_assemble_teaching(settings_values, mesh, _plate(context)))


def _response_method(settings_values, mesh, context, names) -> SolveMethod:
    """SolveMethod of the frequency_response sweep (MembraneBase.solve_frequency_response / plan_frequency_response on
    fem.harmonic) over _memory_estimate's labels; run-time labels as _time_estimate books them."""
    study = _study_values(context.spec, context.registry, context.parameters)
    method = study.get('sweep_method', 'direct')
    dofs, _, entries, _, triangles = _discretisation(settings_values, mesh, context)
    back_end = resolved_back_end(context.solvers) or 'superlu'
    cudss = back_end in CUDSS_BACK_ENDS
    ports = _feature_count(context, 'port')
    sweep = {'method': method, 'solves': 1.0, 'solves_kind': 'exact', 'factorizations': 1.0,
             'factorizations_kind': 'exact'}
    # harmonic_frequency_items: the direct sweep's solve bookkeeping first, then the pencil set-up / reduction
    frequency = [item.label for item in harmonic_frequency_items(dofs, entries, sweep, device_pencil=cudss,
                                                                 term_value_bytes=(8, 8), frequency_terms=bool(ports))]
    bookkeeping = frequency[:1] if method == 'direct' else []
    steps = [_assemble_step(settings_values, mesh, context, names, 'At the first frequency')]
    if ports:
        plate_ports = triangles and _plate(context)
        steps.append(MethodStep(
            'ports', 'Add the ports at each frequency',
            f'Each of the {ports} port(s) adds the outgoing guide modes of its face at that frequency, found again on a '
            f"thin strip of the {'plate' if plate_ports else 'film'} across the port, so waves leave there without "
            'reflecting; an incident mode is the load.',
            work=(_PORT_STRIP_ITEM,), **_port_teaching(plate_ports)))
    steps.append(MethodStep(
        'combine', 'Combine the matrices at each frequency',
        ('The stiffness and mass values are copied to the graphics card once; each factorisation combines them there '
         'for its frequency.' if cudss else
         'Each factorisation first combines stiffness and mass into the one matrix of its frequency.'),
        creates=tuple(names['pencil']), work=tuple(frequency[len(bookkeeping):]), **_combine_teaching(ports)))
    frequencies = study_frequencies(study) if study else []
    steps += frequency_sweep_steps(
        'linear', back_end, study=study, symmetric=True,
        centre=0.5 * (min(frequencies) + max(frequencies)) if frequencies else None,
        solution='One solve gives the complex displacement of every unknown at that frequency.',
        factor=tuple(names['factor']), solve=tuple(names['solve']), reduced=tuple(names['reduced']),
        modes_role='eigen', modes=tuple(names['modes']),
        modes_work=(FACTORISATIONS_ITEM, APPLICATIONS_ITEM) if method == 'modal' else ())
    if names['scattering']:
        steps.append(MethodStep(
            'scattering', 'Send every guide mode in once',
            'With the same factor, each guided mode of each port is sent in alone; the modes that leave through all '
            'ports are one column of the scattering matrix.', creates=tuple(names['scattering'])))
    steps.append(MethodStep(
        'fields', 'Write the fields back to the mesh',
        'The displacement of a shown frequency becomes w on the elements: the result you plot. Probes, ports and mode '
        'projections record every frequency.',
        creates=tuple(names['shown']), work=tuple(bookkeeping), equation=_HARMONIC_FIELD, symbols=_HARMONIC_SYMBOLS))
    set_up = (f'The out-of-plane displacement is solved for at {dofs:,} unknowns of the '
              f'{_element_text(settings_values, mesh, context)}. The build only reads the materials: the matrices '
              'are assembled at the first frequency.')
    return SolveMethod(tuple(steps), set_up=set_up, **_membrane_teaching(mesh, _plate(context)))


def _eigen_method(settings_values, mesh, context, names, search) -> SolveMethod:
    """SolveMethod of the eigenfrequency study (MembraneBase.solve_eigenfrequencies* -> fem.harmonic_resonances on
    the eigen job) over _memory_estimate's labels; search = its eigenpairs wanted, basis size and basis placement."""
    study = _study_values(context.spec, context.registry, context.parameters)
    dofs, _, _, _, _ = _discretisation(settings_values, mesh, context)
    complex_pencil = _complex_pencil(settings_values, context)
    pml = bool(_pml_faces(settings_values)) and mesh.kind == TRIANGLE_MESH
    n_resonances = int(study.get('n_resonances') or 1)
    kind, target = eigen_search(context.spec), float(settings_values['target_frequency'])
    shifts = 1
    if kind == 'targets':
        targets = [float(value) for value in (study.get('target_frequencies') or [])] or [target]
        shifts = len(targets)
        asked = f"the {n_resonances} nearest each of the targets {', '.join(f'{value:.6g}' for value in targets)} Hz"
    elif kind == 'band':
        asked = (f"every resonance from {float(study.get('frequency_min', 0.0)):.6g} to "
                 f"{float(study.get('frequency_max', 0.0)):.6g} Hz")
    else:
        asked = f'the {n_resonances} nearest {target:.6g} Hz' if target > 0.0 else f'the {n_resonances} lowest'
    last = 'filter' if pml else 'iterate'
    eigen = (context.solvers or {}).get('eigen')
    lowest = kind not in ('targets', 'band') and target <= 0.0   # the shift at 0 (as the shift_invert_steps call)
    factorise, iterate = shift_invert_steps(
        'eigen', eigen_factorization(context.solvers, dofs), unknowns=dofs, symmetric=True,
        wanted='the vibrations near the target', n_wanted=search['n_wanted'], n_basis=search['n_basis'],
        lanczos=not complex_pencil, basis_on_device=search['basis_on_device'],
        krylov_schur=search['basis_on_device'], tolerance=float(eigen.values.get('tolerance', 0.0)) if eigen else 0.0,
        shifts=shifts, factor=tuple(names['factor']), applied=tuple(names['solve']), basis=tuple(names['basis']),
        until=last, notation=STIFFNESS_MASS_PENCIL, lowest=kind not in ('targets', 'band') and target <= 0.0)
    searched = (f'A resonance is a vibration the matrices only rescale. Asked for: {asked}. The solver looks for '
                f"{search['n_wanted']} candidates.")
    if kind == 'band':
        searched += (' The band is searched target by target; counting the resonances below each one tells where '
                     'the next goes.')
        factorise = replace(factorise, title=factorise.title.replace('once', 'at each target of the band', 1))
    steps = [_assemble_step(settings_values, mesh, context, names, 'At the start of the study'),
             MethodStep('transform', f'What is searched: {asked}', searched, role='eigen',
                        terms=('eigenvector', 'shift_invert'), **_pencil_teaching(asked, lowest)),
             factorise, iterate]
    if pml:
        steps.append(MethodStep('filter', 'Check the candidates',
                                f'Candidates with more than {PML_RESONANCE_FRACTION:.0%} of their energy in the '
                                'absorbing layers are dropped.',
                                role='eigen', terms=('pml',)))
    ports = _feature_count(context, 'port') if mesh.kind == TRIANGLE_MESH else 0
    if ports:
        steps.insert(2, MethodStep(
            'ports', 'Freeze the ports at the target',
            f'Each of the {ports} port(s) adds the outgoing guide modes of its face at the target frequency (found on a '
            'thin strip across the port), so the search sees a model that radiates as it does near the target.',
            work=(_PORT_STRIP_ITEM,), **_port_teaching(_plate(context))))
        steps.append(MethodStep(
            'refine', 'Correct each resonance for the ports',
            "The ports' terms depend on the frequency, so each candidate is corrected at its own complex frequency: "
            'a matrix factorised near it, a few corrections of shape and frequency until the residual is tiny. The '
            'imaginary part of the frequency is the decay by radiation through the ports (and loss).',
            creates=tuple(names['ports']), work=(_PORT_REFINE_FACTOR_ITEM, _PORT_REFINE_SOLVE_ITEM),
            equation=(r'\mathbf{T}\left( \omega \right) \mathbf{w} &= \left( \mathbf{K} + \mathbf{P}\left( \omega '
                      r'\right) - \omega^{2} \mathbf{M} \right) \mathbf{w} = 0 \\ \mathbf{w}_{k}^{T} \mathbf{T}\left( '
                      r'\omega_{k+1} \right) \mathbf{w}_{k} &= 0, \quad \mathbf{w}_{k+1} = \mathbf{w}_{k} - '
                      r'\mathbf{T}\left( \sigma \right)^{-1} \mathbf{T}\left( \omega_{k+1} \right) \mathbf{w}_{k}'),
            symbols=((r'\mathbf{K}, \mathbf{M}', 'stiffness and mass matrices'),
                     (r'\mathbf{P}\left( \omega \right)', 'the ports at the complex frequency omega'),
                     (r'\mathbf{T}\left( \omega \right)', 'the whole matrix at omega: zero times a resonance shape'),
                     (r'\sigma', 'the frequency of the factorised matrix (the candidate, renewed when the correction '
                                 'slows down)'),
                     (r'\mathbf{w}_{k}, \omega_{k}', 'shape and complex frequency after k corrections'))))
    if _feature_count(context, _SQUEEZE_FILM) and mesh.kind == TRIANGLE_MESH:
        steps.append(MethodStep(
            'films', 'Damp each resonance with the gas film (squeeze film)',
            'For each kept resonance the thin gas film is solved once at its frequency: its pressure gives the damping '
            'and the frequency shift of that resonance.', work=(_FILM_SETUP_ITEM, _FILM_SOLVES_ITEM)))
    steps.append(MethodStep(
        'fields', 'Write the fields back to the mesh',
        'The chosen resonance becomes the displacement w on the elements, scaled to 1 m at its peak: the result you '
        'plot. Choosing another resonance repeats only this step.', diagram='mode_shapes:kind=membrane',
        equation=r'w_{i} \leftarrow \frac{w_{i}}{w_{p}} \times 1 \, \mathrm{m}',
        symbols=((r'w_{i}', 'displacement of unknown i in the chosen resonance shape (any size: the eigenproblem '
                            'fixes only its form)'),
                 (r'w_{p}', 'its largest displacement: the shown shape is real and 1 m there'))))
    set_up = (f'The out-of-plane displacement is solved for at {dofs:,} unknowns of the '
              f'{_element_text(settings_values, mesh, context)}. The build only reads the materials: the matrices '
              'are assembled when the study starts.')
    return SolveMethod(tuple(steps), set_up=set_up, **_membrane_teaching(mesh, _plate(context)))


def _build_items(settings_values, mesh, context, nnz) -> tuple:
    """System build of a study (MembraneBase._ready_system, measured by its assembly_seconds counter): on triangles the
    ScalarHarmonicSystem build counted from the code (scalar_harmonic_build_items), the plate element term and
    interior-penalty edges, the port / mode projection set-up; a line: element assembly and pencil (CPU)."""
    name = context.physics_spec.name   # a TimeContext's name, also read on a MemoryContext (the solve method's labels)
    seconds = ('solvers', name, 'counters', 'assembly_seconds')
    assemblies = ('solvers', name, 'counters', 'assemblies')
    order, plate = element_order(settings_values), _plate(context)
    if mesh.kind != TRIANGLE_MESH:
        local = 4 if plate else order + 1
        coo_entries = 2 * local * local * float(window_cell_count(mesh))   # tension stiffness, mass
        return (te.TimeItem('membrane element assembly', 'assembly', 1.0, 'exact',
                            (te.HostStream(ASSEMBLY_BYTES_PER_COO_ENTRY * coo_entries), te.PythonCalls(ASSEMBLY_CALLS)),
                            counter=assemblies, seconds_counter=seconds),
                te.TimeItem('membrane pencil', 'assembly', 1.0, 'exact',
                            (te.HostStream(PENCIL_BYTES_PER_ENTRY * float(nnz)), te.PythonCalls(50)),
                            seconds_counter=seconds))
    film = _film_fraction(mesh, context)
    items = list(scalar_harmonic_build_items(
        mesh, order, elements=film * int(mesh.n_elements), dofs=_triangle_dofs(settings_values, mesh, context),
        stored_entries=nnz,
        pml=bool(_pml_faces(settings_values)), complex_stiffness=_complex_stiffness(context),
        extra_stiffness_parts=int(plate) + int(bool(_feature_count(context, 'port'))), counter=assemblies,
        seconds_counter=seconds))
    if plate:   # bending_fem element blocks; interior edges <= mesh edges, 12 x 12 blocks of both sides' P2 dofs
        edges = film * float(mesh.n_edges)
        block_entries = edges * 144.0
        items.append(te.TimeItem('plate bending elements and interior-penalty edges', 'assembly', 1.0, 'exact', (
            te.HostStream(PLATE_EDGE_BYTES_PER_POINT_ENTRY * _PLATE_EDGE_POINTS * block_entries
                          + ASSEMBLY_BYTES_PER_COO_ENTRY * (block_entries + 36.0 * film * float(mesh.n_elements))),
            te.PythonCalls(PLATE_EDGE_CALLS_PER_CHUNK * math.ceil(edges / CHUNK_ITEMS))), seconds_counter=seconds))
    guides = _feature_count(context, 'port', 'mode_projection')
    if guides:
        items.append(te.TimeItem('port / mode projection set-up', 'setup', float(guides), 'exact',
                                 (te.HostStream(PORT_SETUP_BYTES_PER_EDGE * float(mesh.n_edges)),
                                  te.PythonCalls(PORT_SETUP_CALLS)), seconds_counter=seconds))
    return tuple(items)


def _plate_port_pencils(mesh, context) -> list:
    """Companion pencil size (2 n, n = w and w' per port node) of each enabled plate port: nodes = its outer face's
    length over the mean node spacing (any other selection: the square domain's sqrt(n_nodes))."""
    x_lo, x_hi, y_lo, y_hi = (float(value) for value in mesh.extent)
    spacing = math.sqrt((x_hi - x_lo) * (y_hi - y_lo) / max(int(mesh.n_nodes), 1))
    face_lengths = {'x_lo': y_hi - y_lo, 'x_hi': y_hi - y_lo, 'y_lo': x_hi - x_lo, 'y_hi': x_hi - x_lo}
    pencils = []
    for port in _enabled_features(context.physics_spec, 'port'):
        lengths = [face_lengths.get(entity) for entity in port.selection or ()]
        known = bool(lengths) and None not in lengths
        pencils.append(4.0 * (sum(lengths) / spacing + 1.0 if known else math.sqrt(float(mesh.n_nodes))))
    return pencils


def _time_estimate(settings_values, mesh, context):
    """The system build (_build_items); eigenfrequency: one shift-invert of the 'eigen' role; frequency_response: the
    study's harmonic_factorizations of the 'linear' role with the host work around them (harmonic_frequency_items:
    solve bookkeeping, the host reduced operator or the DevicePencil set-up; a reduced sweep: its back
    substitutions, basis items and the modal shift-invert; frequency_sweep_counts). Host factor scales on triangles:
    FEM_FILL_FACTOR (a plate x BENDING_SEPARATOR_WIDTH^3, its solves x ^2); other studies only the build (refused by
    validation)."""
    dofs, _, entries, _, triangles = _discretisation(settings_values, mesh, context)
    unknowns, nnz = float(dofs), float(entries)
    # a later Bloch wave vector of a reused sweep keeps the system (set_bloch_k), but for the loss of a film that may
    # kink at the periodic sides
    kept = static_state_kept(context) and not (context.material_sets(FILM_BENDING_ARRAY)
                                               and context.material_sets(BENDING_LOSS_ARRAY))
    plate = triangles and _plate(context)
    host_fill = (FEM_FILL_FACTOR if triangles else 1.0) * (BENDING_SEPARATOR_WIDTH ** 2 if plate else 1.0)
    host_factor = (FEM_FILL_FACTOR if triangles else 1.0) * (BENDING_SEPARATOR_WIDTH ** 3 if plate else 1.0)
    film_unknowns, film_fill, film_factor = unknowns, host_fill, host_factor
    if _deflects_in_plane(mesh, context):      # fronts three times as wide on the same nodes
        film_unknowns, host_fill, host_factor = unknowns / 3.0, 3.0 * host_fill, 3.0 ** 1.5 * host_factor
    build = rest_shape_time(te.TimeEstimate(() if kept else _build_items(settings_values, mesh, context, nnz)), context,
                            unknowns, host_factor, host_fill)

    def scales(cudss):
        return {'factor_scale': host_factor, 'solve_scale': host_fill, **({} if cudss else {'backend': 'cpu'})}
    study = context.study.type
    if time_domain(context):   # definition_transient: per-step products and back substitution, dt_limit time_step
        return transient_time(build, settings_values, context, unknowns, nnz, scales, triangles)
    if study == EIGENFREQUENCY_STUDY:
        cudss = eigen_factorization(context.solvers) in CUDSS_FACTORIZATIONS
        complex_pencil = _complex_pencil(settings_values, context)
        resonances = int(context.count('eigenpairs', 1) or 1)   # per shift
        shift_work, _ = eigen_search_counts(context)   # one shift-invert per shift of the eigenfrequency search
        films = _squeeze_film_time(settings_values, mesh, context)   # squeeze_film_damping features, if any
        ports = _port_resonance_time(settings_values, mesh, context, unknowns, nnz, host_factor, host_fill)
        stretching = ()
        if triangles and not cudss and context.material_sets(SHEET_MODULUS_ARRAY):   # duffing_rows (small on cuDSS)
            lossy = context.material_sets(STRETCHING_LOSS_ARRAY)   # one loss factor everywhere: no solves of its own
            solves = ((5.0 if lossy else 3.0) if complex_pencil else 2.0 if lossy else 1.0) * float(context.count('resonances') or resonances)
            stretching = (te.TimeEstimate((te.TimeItem(
                'Duffing coefficients: in-plane factor and solves of the stretched film', 'solve', 1.0, 'exact',
                (te.HostLU(2.0 * film_unknowns, dimensions=2, scale=film_factor),
                 te.HostSolve(2.0 * film_unknowns, dimensions=2, scale=solves * film_fill))),)),)
        if triangles and _rise_known(context):   # MembraneBase._judge_frequencies: one form after the solve
            blocks = 36.0 * _film_fraction(mesh, context) * float(mesh.n_elements)
            stretching += (te.TimeEstimate((te.TimeItem(
                'bending form of the frequencies', 'assembly', 1.0, 'exact',
                (te.HostStream(ASSEMBLY_BYTES_PER_COO_ENTRY * blocks), te.PythonCalls(ASSEMBLY_CALLS))),)),)
        return te.combine((build, *stretching, context.solver_work(
            'eigen', unknowns=unknowns, nnz=nnz, value_bytes=16 if complex_pencil else 8, dimensions=2,
            eigenpairs=(2 * resonances if complex_pencil else resonances) + 4, **shift_work, **scales(cudss)))
            + (() if films is None else (films,)) + (() if ports is None else (ports,)))
    if study == NONLINEAR_VIBRATION_STUDY:
        def film_scales(cudss):
            return {**scales(cudss), 'factor_scale': film_factor, 'solve_scale': film_fill}
        return te.combine((build, *steady_state_work(context, unknowns, nnz, scales,
                                                     resolved_back_end(context.solvers) in CUDSS_BACK_ENDS, triangles,
                                                     stretching_operator_bytes(film_unknowns, triangles), film_unknowns,
                                                     film_scales)))
    if study == FREQUENCY_RESPONSE_STUDY:   # the factorisations are the study's harmonic_factorizations (sweep_method)
        from ...model.definition_helpers import frequency_sweep_counts, reduced_sweep_time_items
        sweep = frequency_sweep_counts(context)
        cudss = resolved_back_end(context.solvers) in CUDSS_BACK_ENDS
        pml = bool(_pml_faces(settings_values)) and triangles
        stiffness_bytes = 16 if pml or _complex_stiffness(context) else 8
        # ports add their DtN block per frequency (frequency_terms): on a DevicePencil at slots mapped once
        # (factorize_pencil extra=, a few entries), else with the reduced operator by pattern_sum on the host
        ports = _feature_count(context, 'port')
        frequency_items = harmonic_frequency_items(
            unknowns, nnz, sweep, device_pencil=cudss,
            term_value_bytes=(stiffness_bytes, 16 if pml else 8) + ((16 if pml else 8,) if _viscous(context) else ()),
            frequency_terms=bool(ports))
        port_items = ()
        if triangles and ports:   # dense strip modes per port and frequency
            port_items = (te.TimeItem(_PORT_STRIP_ITEM, 'solve',
                                      ports * sweep['factorizations'], sweep['factorizations_kind'],
                                      (te.DenseFlops(_port_strip_flops(settings_values, mesh, context), host=True),
                                       te.PythonCalls(60))),)
        # a DevicePencil / HostPencil of real terms without ports factors real, the complex rhs as two real solves
        # (_complex_response); host SuperLU factors the complex copy
        real_factor = ((cudss or _host_direct_factor(context) is not None)
                       and not _complex_response(settings_values, context))
        parts = [build, te.TimeEstimate((*frequency_items, *port_items, *reduced_sweep_time_items(sweep, unknowns))),
                 context.solver_work(
            'linear', unknowns=unknowns, nnz=nnz, value_bytes=8 if real_factor else 16, dimensions=2,
            solves=sweep['solves'], rhs=2.0 if real_factor else 1.0 + sparameter_modes(context),
            solves_kind=sweep['solves_kind'], factorizations=sweep['factorizations'],
            factorizations_kind=sweep['factorizations_kind'], device_values=cudss, **scales(cudss))]
        if sweep['eigenpairs']:   # modal basis: one shift-invert of the 'eigen' role at the band centre
            cudss_eigen = eigen_factorization(context.solvers) in CUDSS_FACTORIZATIONS
            parts.append(context.solver_work(
                'eigen', unknowns=unknowns, nnz=nnz, value_bytes=16 if _complex_pencil(settings_values, context) else 8,
                dimensions=2, solves=1.0, factorizations=1.0, eigenpairs=sweep['eigenpairs'] + 4,
                **scales(cudss_eigen)))
        return te.combine(tuple(parts))
    return build


def _port_resonance_time(settings_values, mesh, context, unknowns, nnz, factor_scale, solve_scale):
    """Eigenfrequency with ports (port_resonances.py; None without ports or off triangles): the port terms at the
    target, then per kept resonance host SuperLU factors of the complex T(omega) and residual inverse iterations, each
    with the port strip modes at the new omega (secant steps included: a few per iteration); counters
    port_resonance_factorizations / _iterations (MembraneFEMPhysics.work_counters)."""
    ports = _feature_count(context, 'port')
    if not ports or mesh.kind != TRIANGLE_MESH:
        return None
    name = context.physics_spec.name
    resonances = float(context.count('resonances') or context.count('eigenpairs', 1) or 1)
    strip = te.DenseFlops(_port_strip_flops(settings_values, mesh, context), host=True)
    return te.TimeEstimate((
        te.TimeItem(_PORT_REFINE_FACTOR_ITEM, 'factorisation', PORT_RESONANCE_FACTORIZATIONS * resonances, 'guess',
                    (te.HostLU(unknowns, dimensions=2, complex=True, scale=factor_scale), te.PythonCalls(20)),
                    counter=('solvers', name, 'counters', 'port_resonance_factorizations')),
        te.TimeItem(_PORT_REFINE_SOLVE_ITEM, 'iteration', PORT_RESONANCE_ITERATIONS * resonances, 'guess',
                    (te.HostSolve(unknowns, dimensions=2, complex=True, scale=solve_scale),
                     te.HostStream(4.0 * COMPLEX128_CSR_ENTRY_BYTES * nnz),   # K u, M u, T u (+ the T copy)
                     te.DenseFlops(4.0 * strip.flops, host=True), te.PythonCalls(40 * ports)),
                    counter=('solvers', name, 'counters', 'port_resonance_iterations')),
        # the search's frozen terms, then three frequencies per resonance (port_loss_rates)
        te.TimeItem(_PORT_STRIP_ITEM, 'solve', ports * (1.0 + 3.0 * resonances), 'guess',
                    (strip, te.PythonCalls(60))),
    ))


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    """GUI text of the discretisation on mesh_kind and, on rectangular cells of a 2D model, the refusal."""
    order = 'quadratic' if element_order(settings_values) == 2 else 'linear'
    if mesh_kind == TRIANGLE_MESH:
        return (f'Finite elements on triangles ({order} elements) for the complex out-of-plane displacement: one direct '
                'sparse solve per frequency on the CPU (or on the GPU with a cuDSS linear solver, for large meshes); '
                'resonances are found nearest the eigenfrequency target. Curved outlines are followed exactly with '
                'quadratic elements; an optional absorbing layer (perfectly matched layer, PML) rings the chosen '
                'faces. With a bending stiffness the plate term penalises slope jumps between quadratic elements (the '
                'absorbing layer, ports and mode projections work for the plate too, with numerically computed guide '
                'modes); ports also on sections of a face, and in eigenfrequency studies (radiating resonances); '
                'periodic faces model one cell of a periodic film.',
                [])
    if spec.dimensions == 1:
        return (f'Line elements ({order}; cubic with value and slope when a material sets a bending stiffness) on the '
                'cells of the 1D model: a string or plate strip, or the cross-section of a membrane guide with the '
                'axial wavenumber setting.', [])
    return ('Rectangular cells are not supported for a 2D membrane.',
            ['A 2D membrane needs a triangle mesh: change the mesh kind to triangles.'])


# ---- squeeze_film_damping estimates (uncalibrated, as definition3d's): the film's Lagrange dofs bounded by the mesh's
# P2 dofs, stored entries per row, host SuperLU of the complex film operator over the 5-point curve
_SQUEEZE_FILM = 'squeeze_film_damping'
_FILM_ENTRIES_PER_DOF = 15
_FILM_LU_TIME_SCALE = 3.0
_FILM_PYTHON_CALLS = 40      # load, solve and force per film and resonance
_FILM_SETUP_CALLS = 200      # dof map, conditions and the mass matrix per film (once per footprint)
_INT64_BYTES = 8
_FILM_SETUP_ITEM = 'squeeze film set-up (per film)'                        # run-time item labels (solve method steps)
_FILM_SOLVES_ITEM = 'squeeze film pressure solves (per film and resonance)'


def _film_unknowns(mesh, n_selected_elements=None) -> int:
    """P2 film dofs: the mesh's nodes + edges, scaled by the selected element share when known (an upper bound)."""
    dofs = int(mesh.n_nodes) + int(mesh.n_edges)
    if n_selected_elements:
        dofs = int(dofs * min(1.0, float(n_selected_elements) / max(int(mesh.n_elements), 1))) + 1
    return max(dofs, 1)


def _squeeze_film_time(settings_values, mesh, context):
    """Eigenfrequency study with enabled squeeze films on triangles: per film one set-up and factor (incompressible:
    reused for every mode), per film and resonance a complex SuperLU factor + solve (bounded); None without films."""
    films = _feature_count(context, _SQUEEZE_FILM) if mesh.kind == TRIANGLE_MESH else 0
    if not films:
        return None
    unknowns = float(_film_unknowns(mesh))
    lu = (te.HostLU(unknowns, dimensions=2, complex=True, scale=_FILM_LU_TIME_SCALE),
          te.HostSolve(unknowns, dimensions=2, complex=True, scale=_FILM_LU_TIME_SCALE))
    return te.TimeEstimate((
        te.TimeItem(_FILM_SETUP_ITEM, 'setup', float(films), 'exact',
                    (te.HostStream(_FILM_ENTRIES_PER_DOF * unknowns * (COMPLEX128_BYTES + _INT64_BYTES)),
                     te.PythonCalls(_FILM_SETUP_CALLS))),
        te.TimeItem(_FILM_SOLVES_ITEM, 'solve', **kept_resonance_count(context, float(films)),
                    ops=lu + (te.HostStream(_FILM_ENTRIES_PER_DOF * unknowns * COMPLEX128_BYTES),
                              te.PythonCalls(_FILM_PYTHON_CALLS)))))


def _squeeze_film_memory(values, n_selected_cells, mesh):
    """Host items of one squeeze film (triangles): dof maps and vectors, the complex pressure operator with its film
    mass and reduced copy, and its complex SuperLU factor (that of a square film: the shape that fills most)."""
    unknowns = _film_unknowns(mesh, n_selected_cells)
    entries = _FILM_ENTRIES_PER_DOF * unknowns
    return MemoryEstimate.from_items(host_items=(
        ('squeeze film dof maps and vectors', 12 * _INT64_BYTES * unknowns + 6 * COMPLEX128_BYTES * unknowns),
        ('squeeze film complex pressure operator, mass and reduced copy', 3 * COMPLEX128_CSR_ENTRY_BYTES * entries),
        ('squeeze film complex SuperLU factor', superlu_host_bytes(
            size_factor_entries(unknowns / 4, 2), unknowns, entries))))   # P2: a vertex and 3 edges per vertex


# ---- type ----
_PRESSURE_PARAMS = (
    Param('pressure', 'float', 1.0, label='Pressure amplitude', unit='Pa', field_dependent=True,
          help='Positive along +w; the PML ring takes none.',
          tip='Amplitude of the pressure pushing the membrane out of its plane.'),
    Param('phase', 'float', 0.0, label='Phase', unit='deg',
          help='Drive phase (exp(+j omega t)); frequency domain only (a time_dependent study needs 0).',
          tip='Phase shift of this drive in degrees.'),
    TIME_FUNCTION_PARAM,
)
_LINE_FORCE_PARAMS = (
    Param('force', 'float', 1.0, label='Force per length', unit='N/m',
          help='Positive along +w. Several on one face add; on a clamped face it does nothing.',
          tip='Out-of-plane force per length of edge.'),
    _PRESSURE_PARAMS[1],
    TIME_FUNCTION_PARAM,
)
_POINT_FORCE_PARAMS = (
    Param('force', 'float', 1e-6, label='Force', unit='N',
          help='Positive along +w; 1D models: per unit length along y (N/m), times ribbon_width where it is set.',
          tip='Out-of-plane force at the point.'),
    _PRESSURE_PARAMS[1],
    TIME_FUNCTION_PARAM,
)
_PORT_PARAMS = (
    Param('mode_count', 'int', 10, label='Modes', unit='1', min=1, max=200,
          help='Strip modes phi_n the port absorbs exactly (propagating and evanescent; see the description); higher '
               'modes see a free edge, so keep the port where their near field has decayed (exp(-n pi d / W)) or '
               'raise the count. A plate port absorbs every numeric strip mode (two per free strip dof); there '
               'mode_count is the number reported and allowed as incident modes (by cut-off: propagating first, then '
               'by decay; the bending-dominated evanescent family comes late) and must cover the propagating modes '
               'for the power balance.',
          tip='How many guide modes the port absorbs without reflection; 10 is plenty unless a scatterer is close.\n\n'
              'On a plate the port absorbs every mode anyway; the count sets how many are reported.'),
    Param('incident_mode', 'int', 0, label='Incident mode', unit='1', min=0, max=400,
          help='Mode m sent in (0 = none: the port only absorbs). On a guide with a symmetry / antisymmetry wall, m '
               'counts on the unfolded (full-width) guide: a symmetry wall admits odd m (half mode (m + 1) / 2), an '
               'antisymmetry wall even m (half mode m / 2); the other parity is a build error unless the study runs '
               'parity_sectors. A plate port numbers its modes on the drawn guide (by cut-off), also on a half guide.',
          tip='Which guide mode enters the model here; 0 means the port only absorbs.\n\nIn a half model the number '
              'counts the modes of the full-width guide.'),
    Param('amplitude', 'float', 1e-9, label='Incident amplitude', unit='m',
          help='A of the incident w profile A phi_m(s) at the port face.',
          tip='Size of the incoming wave at the port.'),
    _PRESSURE_PARAMS[1],
    Param('incident_modes', 'float_list', None, label='Incident modes', unit='1', min=1.0, optional=True,
          help='Several incident modes (whole numbers, numbered as incident_mode); non-empty, it replaces '
               'incident_mode. Both parities about a mirror wall (e.g. 1 and 2 on a half guide) need parity_sectors.',
          tip='Several guide modes entering together, for example 1 and 2; leave empty to use the single incident '
              'mode above.'),
    Param('incident_amplitudes', 'float_list', None, label='Incident amplitudes', unit='m', optional=True,
          help='Per entry of incident_modes (empty: amplitude for each).',
          tip='Size of each incoming mode, in the order of the incident modes.'),
    Param('incident_phases', 'float_list', None, label='Incident phases', unit='deg', optional=True,
          help='Per entry of incident_modes (empty: phase for each).',
          tip='Phase of each incoming mode, in the order of the incident modes.'),
    Param('sector_drive', 'bool', False, label='Parity-sector drive',
          help='Set by the study setting parity_sectors on its sector copies (leave it off): an incident mode of a '
               'guide ending on a mirror face is driven at 2 A in the sector of its parity, not at all in the other '
               '(sector mean A).',
          tip="Set automatically by the study setting 'Parity sectors'; leave it off."),
    Param('tension_tolerance', 'float', PORT_UNIFORM_RTOL, label='Shear tolerance', unit='1', min=0.0,
          min_exclusive=True, max=1.0,
          help='Largest accepted shear |tension_xy| / |T_nn| in a port element (the strip modes assume principal axes '
               'along the face, so the outside guide drops the shear); above it the first solve fails to build. Raise '
               'it (e.g. 1e-2) for a tension from a solid (solid_membrane_tension): a shear above '
               f'{PORT_UNIFORM_RTOL:g} gives a RuntimeWarning and the extra medium_warning, and the port reflects at '
               'about the level of the shear ratio. Tension, areal density, loss factor and bending stiffness may '
               'vary along the port (numeric strip modes of the cut).',
          tip='How much shear tension a port tolerates before it is refused.\n\nKeep the default for a film with '
              'principal axes along the face; raise it for a tension taken from a solid, at the cost of small '
              'reflections.'),
    Param('section_start', 'float', None, label='Section start', unit='m', optional=True,
          help='Start of the port along its face (x on a y face, y on an x face; empty: the whole face, then '
               'section_end must be empty too). Both ends must lie on mesh nodes of the face (a point object or a '
               'shape corner there, or the end of the membrane); an end inside the membrane edge is a clamped wall of '
               'the outside guide. Several ports may share a face on sections that do not overlap.',
          tip='Where the port begins along its face; empty uses the whole face.\n\nUse sections to put several '
              'ports side by side on one face (each a separate outside guide).'),
    Param('section_end', 'float', None, label='Section end', unit='m', optional=True,
          help='End of the port along its face (> section_start; empty: the whole face).',
          tip='Where the port ends along its face; empty uses the whole face.'),
)
_PROJECTION_PARAMS = (
    Param('guide_axis', 'choice', 'y', label='Guide direction', choices=_AXES,
          choice_labels=(('x', 'Along x'), ('y', 'Along y')),
          help='Axis the guide runs along; the projection integrates across the other axis.',
          tip='Direction in which the guide runs.'),
    Param('cross_start', 'float', None, label='Guide wall start', unit='m', optional=True,
          help='First guide wall across the guide (empty: the window edge).',
          tip='Position of the first wall of the guide; empty uses the domain edge.'),
    Param('cross_end', 'float', None, label='Guide wall end', unit='m', optional=True,
          help='Second guide wall (empty: the window edge); W = cross_end - cross_start.',
          tip='Position of the second wall of the guide; empty uses the domain edge.'),
    Param('start', 'float', None, label='First position', unit='m', optional=True,
          help='First sampled position along the guide (empty: the window edge).',
          tip='Where the sampled stretch of the guide starts; empty uses the domain edge.'),
    Param('end', 'float', None, label='Last position', unit='m', optional=True,
          help='Last sampled position (empty: the window edge).',
          tip='Where the sampled stretch of the guide ends; empty uses the domain edge.'),
    Param('points', 'int', 101, label='Positions', unit='1', min=2, max=100000,
          help='Equally spaced positions from start to end.',
          tip='How many positions along the guide are sampled.'),
    Param('mode_count', 'int', 3, label='Modes', unit='1', min=1, max=200,
          help='Profiles phi_n, n = 1 .. mode_count (a wall on a symmetry face: sin / cos((n - 1/2) pi (s - '
               'cross_start) / W); a plate: the first mode_count numeric plate strip modes by cut-off).',
          tip='How many guide modes are extracted.'),
    Param('result_axis', 'choice', 'position', label='Result versus', choices=('position', 'frequency'),
          choice_labels=(('position', 'Position along the guide'),
                         ('frequency', 'Frequency (mode power averaged along the guide)')),
          help="'position': a_n(p) of the shown solution vs position. 'frequency' (frequency_response only): the "
               'guide-averaged mode powers vs frequency (see the description).',
          tip='Show the mode amplitudes along the guide, or the guide-averaged mode power versus frequency.'),
    Param('average_start', 'float', None, label='Averaging start', unit='m', optional=True,
          visible_if=(('result_axis', ('frequency',)),),
          help='First position of the averaging window (empty: start).',
          tip='Where the averaging along the guide starts; empty uses the first sampled position.'),
    Param('average_end', 'float', None, label='Averaging end', unit='m', optional=True,
          visible_if=(('result_axis', ('frequency',)),),
          help='Last position of the averaging window (empty: end); a build error when no sampled position lies '
               'inside.',
          tip='Where the averaging along the guide ends; empty uses the last sampled position.'),
)
_GAS_COLUMNS_TEXT = (
    'gas_damping c = -Re F [kg/s] and gas_stiffness k = omega Im F [N/m] of the modal gas force F = int p conj(w) dA '
    'per unit modal velocity (both scale with the square of the shape normalisation), gamma_gas = c / m_eff [1/s] '
    '(energy decay rate = linewidth in rad/s) and q_gas = omega m_eff / c, m_eff = int rho_s |w|^2 dA (gamma_gas and '
    'q_gas independent of the normalisation)')
_SQUEEZE_FILM_PARAMS = (
    *SQUEEZE_FILM_GAS_STATE_PARAMS,   # gap, gas state and etch holes (model.definition_gas_film)
    Param('vents', 'choice', 'open_edges', label='Vented edges', choices=MEMBRANE_VENT_CHOICES,
          choice_labels=(('open_edges', 'Free edges and holes vented'), ('all', 'Every edge vented'),
                         ('none', 'Closed (no vent)')),
          help='Footprint edges venting to the ambient (p = 0; the others sealed, no flux). open_edges: free edges, '
               'hole outlines, footprint edges inside the membrane and antisymmetry faces (odd pressure) vent; window '
               'edges of clamped / simply_supported / symmetry faces, symmetry outlines and held edges with membrane '
               'on both sides (clamped_line / simply_supported_line, held object outlines inside the film) are sealed '
               '(a clamped outline with a hole outside vents as a hole outline). all: every footprint edge; none: a '
               'closed film (needs ambient_pressure > 0: a trapped gas spring). Drawn holes vent without flow '
               'resistance (perforation: undrawn ones with it).',
          tip='Where the gas can escape from the gap: by default at free edges and through holes; clamped edges and '
              'symmetry planes are sealed.'),
)
_BEAM_SPOT_PARAMS = (
    Param('spot_x', 'float', None, label='Spot x', unit='m', optional=True,
          help='x of the beam centre on the film; empty: the centre of the mesh window.',
          tip='Where the laser hits the membrane (x); empty = the middle.'),
    Param('spot_y', 'float', None, label='Spot y', unit='m', optional=True,
          help='y of the beam centre on the film; empty: the centre of the mesh window.',
          tip='Where the laser hits the membrane (y); empty = the middle.'),
    Param('waist', 'float', 5e-5, label='Beam waist', unit='m', min=0.0, min_exclusive=True,
          help='1/e^2 intensity radius w of the Gaussian spot, I = 2 / (pi w^2) exp(-2 r^2 / w^2). Below half the beam '
               'power on the film (spot_fraction) the run warns: the light that misses it reads no motion.',
          tip='Radius of the laser spot on the membrane.'),
    Param('cavity_length', 'float', 0.01, label='Cavity length', unit='m', min=0.0, min_exclusive=True,
          help='Fabry-Perot length L of the membrane-in-the-middle cavity: frequency pull 2 |r| omega_c / L (the '
               'largest, at the steepest membrane position). Unused when frequency_pull > 0.',
          tip='Length of the optical cavity the membrane sits in.'),
    Param('wavelength', 'float', 1.064e-6, label='Wavelength', unit='m', min=0.0, min_exclusive=True,
          help='Vacuum wavelength of the cavity light (omega_c = 2 pi c / lambda and the film reflectivity).',
          tip='Wavelength of the laser in vacuum.'),
    Param('membrane_index', 'float', 2.0, label='Film refractive index', unit='1', min=1.0,
          help='Refractive index n of the film for its reflectivity as a lossless slab (silicon nitride: about 2.0 '
               'at 1064 nm).',
          tip='Refractive index of the membrane material (silicon nitride: about 2).'),
    Param('membrane_thickness', 'float', None, label='Film thickness', unit='m', min=0.0, min_exclusive=True,
          help='Thickness d of the film for its reflectivity |r| = |(n^2 - 1) sin(n k d)| / |(n^2 + 1) sin(n k d) + 2 '
               'j n cos(n k d)| (required: the membrane physics has no thickness; areal_density = density x d).',
          tip='Thickness of the membrane (for example 50 nm), used for how much light it reflects.'),
    Param('frequency_pull', 'float', 0.0, label='Frequency pull', unit='Hz/m', min=0.0,
          help='dw_c / dx / (2 pi) of the cavity per metre of film displacement; 0 = 2 |r| omega_c / L / (2 pi) from '
               'the slab reflectivity.',
          tip='How fast the cavity frequency moves with the membrane, in Hz per metre; 0 computes it from the film '
              'reflectivity and the cavity length.'),
)

_MOBILITY_PARAM = Param(
    'mobility', 'expression', None, label='Mobility of the support', unit='m/(s N)', optional=True, variables=('f',),
    help='Velocity of the support per transverse force of the film on it, both along z and in phase (the real part of the '
         'complex mobility): a number, or an expression of the frequency f [Hz] of the mode, for a table interpolate(f, '
         'f1, y1, f2, y2, ...). The film is solved with the clamp at rest; the mobility only gives the loss into the '
         f"support, to first order, in the resonance_table: <clamp>{CLAMP_FORCE} [N per m of peak amplitude], the total force of the "
         f'mode on the clamp, <clamp>{CLAMP_Q} = modal_mass omega^3 / (mobility {CLAMP_FORCE[1:]}^2), the Q of that loss alone, and '
         f'{TOTAL_Q}, all clamps and q_factor together. <clamp> is the name of this feature, with _<face or object> when it '
         'selects several: each is a clamp of its own, as is each separate place where the film ends on one; in a half model the force is '
         'that of the whole clamp, and the Q counts its mirror image in. 0: a support '
         'that does not move, for the forces alone. Of an endless plate of thickness h, density rho and bending stiffness D '
         'far from its edges the mobility is 1 / (8 sqrt(D rho h)) at every frequency, as long as h is far below the '
         'wavelength. From a frequency_response of the support (solid_mechanics, solid_mechanics_3d) under a force F on the '
         'place of the clamp: -2 pi f Im(u) / F of its displacement u there (exp(+j omega t)). A clamp is one rigid '
         'pad much smaller than the wavelengths in the support; that it tilts, and that waves from two clamps on one '
         'support add up or cancel, is left out (a warning where the forces along a clamp cancel). Eigenfrequency study '
         'with a resonance_table only, not in Bloch cells; in 1D with ribbon_width, which makes the force one in newtons.',
    tip='How easily the support moves: its speed per newton of the force with which the film pulls on it up and down. '
        'With it the resonance table lists the force of each vibration on this clamp and how much quality factor the '
        'loss into the support costs.\n\nA number, or a formula of the frequency f. 0 lists the forces only. Empty: '
        'nothing is listed.')

_FEATURES = (
    FeatureType('clamped', 'Clamped', 'boundary_condition', 'boundary', params=(_MOBILITY_PARAM,),
                summary='Holds the membrane edge still: the selected domain edges or outlines do not move (nor tilt, '
                        'for a plate).',
                description='w = 0 on the selected outer faces (window edge) and object outlines (triangles; 1D: the '
                            'ends x_lo / x_hi); with a bending_stiffness also dw/dn = 0 (1D: w\' = 0; triangles: '
                            'weakly, Nitsche, on each side of an outline). Unheld edges are free (zero transverse force '
                            'and moment). With bending_loss_factor most of the loss sits here. '
                            'A clamp beats a line force on the same face; not on a periodic face. Line '
                            'objects: clamped_line. mobility: the loss into a support that gives way a little.',
                apply=_apply_clamped, validate=_validate_boundary_feature, grids=_GRIDS),
    FeatureType('clamped_line', 'Clamped line', 'boundary_condition', 'line', object_kinds=('line',),
                summary='Holds the membrane still along drawn lines inside it, such as a thin clamped wall or iris '
                        '(nor tilt, for a plate).',
                description='w = 0 on the mesh edges of the selected line objects (any direction, the part inside the '
                            'window; the mesher puts element edges on them); with a bending_stiffness also dw/dn = 0 '
                            'weakly on each side. The sides stay one membrane otherwise: a line across a strip splits '
                            'it into two clamped strips. Validation warns for a line end on a periodic side (unless '
                            'the line spans the period: its image must be held too) and for a line reaching beyond '
                            'the window.',
                apply=_apply_clamped, validate=_validate_line_hold, grids=(TRIANGLE_MESH,)),
    FeatureType('simply_supported_line', 'Simply supported line', 'boundary_condition', 'line',
                object_kinds=('line',),
                summary='Holds the membrane in place along drawn lines inside it but lets a plate rotate about them.',
                description='w = 0 on the selected line objects (as clamped_line), the slope free: with a '
                            'bending_stiffness it stays continuous across the line (a line support of a continuous '
                            'plate). Without bending_stiffness the same as clamped_line.',
                apply=_apply_simply_supported, validate=_validate_line_hold, grids=(TRIANGLE_MESH,)),
    FeatureType('simply_supported', 'Simply supported', 'boundary_condition', 'boundary',
                summary='Holds the edge in place but lets it tilt: the selected edges do not move, a plate may rotate '
                        'about them.',
                description='w = 0 on the selected outer faces and object outlines (1D: the ends), the slope free '
                            '(M_nn = 0 with plate_poisson_ratio). Without bending_stiffness the same as clamped. Not on '
                            'a periodic face. Line objects: simply_supported_line.',
                apply=_apply_simply_supported, validate=_validate_boundary_feature, grids=_GRIDS),
    FeatureType('symmetry', 'Symmetry', 'boundary_condition', 'boundary',
                summary='Makes the selected edges a mirror plane for vibrations that are the same on both sides of '
                        'it, so only half (or a quarter) of a symmetric membrane needs to be drawn.',
                description='Even mirror plane, w(mirrored) = w. Film: a free edge (T dw/dn = 0; needs tension_xy = 0 '
                            'there, a mirrored shear tension changes sign). With a bending_stiffness: dw/dn = 0 (1D: '
                            'w\' = 0; triangles: weakly, Nitsche) with w free and zero transverse shear. On outer faces '
                            '(1D: x_lo / x_hi) and straight object outlines; not on a PML or periodic face. A face also '
                            'held by clamped / simply_supported / antisymmetry is held (warning). This run gives the '
                            'even modes, a second with antisymmetry the odd ones. A port or mode_projection guide '
                            'ending here takes the wall as free (half-guide profiles). Its outer faces are model mirror '
                            'planes: fields unfold w even across them, derived values touching them add the signed '
                            'image (an integral of w x 2), and the '
                            'study setting parity_sectors swaps symmetry / antisymmetry on them per sector run.',
                apply=_apply_symmetry, validate=_validate_boundary_feature, grids=_GRIDS),
    FeatureType('antisymmetry', 'Antisymmetry', 'boundary_condition', 'boundary',
                summary='Makes the selected edges a mirror plane for vibrations that change sign across it, so only '
                        'half (or a quarter) of a symmetric membrane needs to be drawn.',
                description='Odd mirror plane, w(mirrored) = -w: the hold of simply_supported (w = 0, slope free). On '
                            'outer faces (1D: x_lo / x_hi) and straight object outlines; not on a PML or periodic face. '
                            'Its outer faces are model mirror planes: fields unfold w odd across them, derived values '
                            'touching them add the signed image (an integral of w gives 0, of w^2 x 2), '
                            'parity_sectors swaps the feature per sector run. A '
                            'squeeze_film_damping film vents on its faces (odd pressure).',
                apply=_apply_antisymmetry, validate=_validate_boundary_feature, grids=_GRIDS),
    FeatureType('pressure_load', 'Pressure load', 'source', 'domain', params=_PRESSURE_PARAMS,
                summary='Drives the membrane with a pressure on the selected domains (frequency response or time '
                        'dependent).',
                description='p e^(j phase) on the selected elements (1D: cells), int p v dA; frequency_response, or '
                            'time_dependent as p time_function(t) (phase 0).',
                apply=_apply_pressure, grids=_GRIDS),
    FeatureType('line_force', 'Line force', 'source', 'boundary', params=_LINE_FORCE_PARAMS,
                summary='Drives the membrane with a force along the selected edges (frequency response or time '
                        'dependent).',
                description='F e^(j phase) along the selected outer faces (window edge) and object outlines (both '
                            'sides of an interior outline share it); 1D: at its ends, per unit length along y. '
                            'frequency_response, or time_dependent as F time_function(t); not on a PML face. Interior '
                            'line objects: line_force_line.',
                apply=_apply_line_force, validate=_validate_boundary_feature, grids=_GRIDS),
    FeatureType('point_force', 'Point force', 'source', 'point', params=_POINT_FORCE_PARAMS, object_kinds=('point',),
                summary='Drives the membrane with a force at the selected points (frequency response or time '
                        'dependent).',
                description='F e^(j phase) at each selected point (exact delta load of the element holding it); 1D: a '
                            'line across the strip. frequency_response, or time_dependent as F time_function(t).',
                apply=_apply_point_force, validate=validate_points_inside, grids=_GRIDS),
    FeatureType('line_force_line', 'Line force on a line', 'source', 'line', params=_LINE_FORCE_PARAMS,
                object_kinds=('line',),
                summary='Drives the membrane with a force per length along interior line objects, for example the '
                        'contact line of a stylus or an electrode edge.',
                description='F e^(j phase) [N/m] along the mesh edges of the selected line objects (the mesher embeds '
                            'them; both elements of an edge share its nodes: int F v ds once); triangles only. '
                            'frequency_response, or time_dependent as F time_function(t).',
                apply=_apply_line_force_line, validate=_validate_line_force_line, grids=(TRIANGLE_MESH,)),
    FeatureType('field_probe', 'Displacement probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                result_kind='xy',
                summary='Records the complex out-of-plane displacement at a point for every frequency of a frequency '
                        'response, or the displacement over time in a time-dependent study.',
                description='Complex w at the point (triangles: its mesh node; 1D: x on the line) vs frequency [Hz]: '
                            'series w_re, w_im, w_abs [m], w_phase [rad] (a repeated frequency replaces its sample); '
                            'a two_wave_fit pairs w_re with w_im, a lorentz_fit of w_abs*w_abs gives Q. '
                            'time_dependent: w [m] vs t [s] every step (recorded on the run backend, no host sync).',
                apply=_apply_probe, result=_probe_result, validate=validate_points_inside, grids=_GRIDS,
                result_studies=(FREQUENCY_RESPONSE_STUDY, TIME_DEPENDENT_STUDY), effect_elsewhere=PROBE_EFFECTS),
    FeatureType('resonance_table', 'Resonance table', 'monitor', 'domain', params=(_MIN_REGION_FRACTION_PARAM,),
                min_entities=0, result_kind='table',
                summary="Lists the resonances found by an 'Eigenfrequency' study: frequency, damping and quality "
                        'factor, and with ports how fast the energy leaves through each of them. With a selection '
                        'it also lists the share of each mode inside the selected domains and can drop the modes that live elsewhere.',
                description='Resonances of the last eigenfrequency solve, nearest target_frequency first: columns '
                            'resonance_number, frequency [Hz], frequency_imag [Hz, > 0 decays], q_factor (inf when '
                            'lossless and without ports: ports radiate), pml_fraction (energy share in the PML); '
                            'extras target_frequency, selected_resonance. Frequency vs a parameter: a derived value with source '
                            "'<physics>.<this feature>', expression frequency, operation at, at = 0. With "
                            f"{_SQUEEZE_FILM} features it appends {', '.join(GAS_TABLE_COLUMNS)}: the totals over the "
                            'enabled films. An optional domain selection adds region_energy_fraction (the share of '
                            '1/2 v^H M v + 1/2 w^H K w of the selected elements, their forms assembled alone) and drops '
                            'resonances below min_region_fraction like PML modes (the search widens). One '
                            'resonance_table with a selection per physics; with ports a selection is refused (the '
                            'port refinement does not evaluate region energies). With sheet_youngs_modulus set, or under an electrode with a bias, it appends '
                            'modal_mass [kg], duffing_k3 [N/m^3] (m q\'\' + k q + k3 q^3 = 0, q the displacement at the '
                            'peak of the mode) and amplitude_frequency_coefficient [1/m^2] (see that material property); about a film that rests '
                            'deflected (electrode, static_pressure) duffing_k3 holds the quadratic terms too: the k3 of an even '
                            'spring with the same shift of frequency. '
                            'modal_mass and duffing_k3 are those of the whole film, as the port powers: the drawn part x '
                            '2 per outer face with symmetry or antisymmetry that the film of the mode reaches (a note '
                            'names them; every parity_sectors run too; two opposite faces count x 4 although the film '
                            'then repeats without end). Mirror features on object outlines are not counted, and the '
                            'scalars and domain energies stay those of the drawn part. '
                            'open_sol.circuit.KerrResonator.from_resonance_row(row, input_port, output_port) turns a row '
                            'with these columns into a bistable resonator: switching powers, S-parameters, pulses in '
                            'time, thermal noise (python -m open_sol describe KerrResonator). '
                            'With ports follow the '
                            f"energy decay rates [rad/s] {LOSS_RATE_COLUMN}<port> through each port (all its guide "
                            f"modes) and {LOSS_RATE_COLUMN}{INTERNAL_LOSS} (loss_factor, bending_loss_factor, any PML), whose sum is 2 "
                            'Im(omega) = 2 pi frequency / q_factor: rate = power / energy of the resonance, the '
                            'evanescent near field outside the ports counted in the energy, so that a port with '
                            'guided modes only below their cut-off has rate 0. The sum is exact; the shares hold to '
                            'relative order (1 / q_factor)^2 (a warning names a decay too fast for them, another a '
                            f"sum that does not close). omega / {LOSS_RATE_COLUMN}<port> is the external Q of that "
                            'port. Of degenerate resonances (one frequency, several shapes) the rates are those '
                            'of the shapes as listed: another combination of them divides over the ports differently. '
                            'A half model gives the rates of the '
                            'whole device. '
                            f'With a bending_loss_factor follows {DILUTION_COLUMN}: the elastic energy of the '
                            'resonance over the bending energy of the film that has this loss (its clamped edge layers '
                            'included; without the PML ring). It says how many times the tension dilutes the loss: Q of '
                            f'the bending loss alone = {DILUTION_COLUMN} / bending_loss_factor (several values: their mean '
                            f'weighted by the bending energy), and 1 / Q = loss_factor + bending_loss_factor / '
                            f'{DILUTION_COLUMN} + the share of the ports (+ stretching_loss_factor x the share of the stretching, of '
                            'a film that rests deflected). '
                            f'With a stretching_loss_factor follows {AMPLITUDE_LOSS_COLUMN} [1/m^2]: at peak amplitude a '
                            f'1 / Q = 1 / q_factor + {AMPLITUDE_LOSS_COLUMN} a^2 (see that material property). '
                            f"With a mobility on clamped features follow <clamp>{CLAMP_FORCE}, <clamp>{CLAMP_Q} of each and "
                            f'{TOTAL_Q} (see that parameter). '
                            'The last columns tell how localised a mode is: participation_length [m] (1D) or '
                            'participation_area [m^2] (2D) = (int e)^2 / int e^2 of its kinetic energy e per length or '
                            'area, the length or area itself for a mode spread evenly over it (2/3 of the length of an even '
                            'string, 4/9 of the area of an even rectangle), of the whole film as modal_mass; centre_x '
                            '(and centre_y) [m], the centre of e in the drawn part. The defect mode of a phononic '
                            "crystal without drawing a domain: a derived value of this table with operation 'at_min' and "
                            "by 'participation_length' (or '_area') takes the row of the most localised mode, in a sweep at "
                            "every value; with by e.g. 'participation_length + 10 * abs(centre_x - 2e-3)' not one that sits "
                            'at an edge. To keep to one mode by its shape: follow_resonance of the study.',
                apply=_apply_resonance_table, result=_resonance_table_result, validate=_validate_resonance_table,
                grids=_GRIDS, result_studies=(EIGENFREQUENCY_STUDY,)),
    FeatureType('beam_spot_coupling', 'Beam-spot coupling', 'monitor', None, params=_BEAM_SPOT_PARAMS,
                result_kind='table',
                summary='Estimates the optomechanical coupling of each drum mode to the light of a cavity the '
                        'membrane sits in (membrane in the middle), read through a laser spot.',
                description=('Per resonance of the last eigenfrequency solve (triangle meshes, the whole film: no '
                             'mirror faces or Bloch cells) the Gaussian spot I(r) = 2 / (pi w^2) exp(-2 |r - r0|^2 / '
                             'w^2) at (spot_x, spot_y) reads the mode u (peak 1): spot_overlap O = |int I u dA| / '
                             'max |u|, effective_mass = int rho_s |u|^2 dA / O^2 [kg], zero_point_motion = sqrt(hbar / '
                             '(2 m_eff Omega)) [m], reflectivity |r| of the film as a lossless slab (membrane_index, '
                             'membrane_thickness, wavelength), g0 = G x_zpf / (2 pi) [Hz] with G = 2 |r| omega_c / '
                             'cavity_length (the largest membrane-in-the-middle pull) or 2 pi frequency_pull. Columns '
                             f"{', '.join(BEAM_SPOT_COLUMNS)}; extras spot [m], waist, spot_fraction (beam power on "
                             'the film; < 0.5 warns: the rest reads no motion), frequency_pull [Hz/m], notes. '
                             'A centred spot on '
                             'the fundamental of a rectangle gives m_eff -> m / 4 for w -> 0. A node at the spot: '
                             'm_eff inf, g0 0. Degree 6 quadrature on the window elements without holes.'),
                apply=_apply_beam_spot_coupling, result=_beam_spot_coupling_result,
                validate=_validate_beam_spot_coupling, memory_estimate=_beam_spot_memory, grids=(TRIANGLE_MESH,),
                result_studies=(EIGENFREQUENCY_STUDY,)),
    FeatureType(_SQUEEZE_FILM, 'Squeeze-film damping', 'monitor', 'domain', params=_SQUEEZE_FILM_PARAMS,
                result_kind='table',
                summary='Estimates how much a thin gas layer between the membrane and a fixed wall under or over it '
                        'damps each vibration mode, as in micromechanical (MEMS) resonators.',
                description=('Gas damping of a thin film (gap H) between the selected domains (the footprint) and a '
                             'fixed parallel wall, per resonance after the eigenfrequency solve (the modes are '
                             'unchanged, a frequency_response is not damped by it; c and k are quadratic in w, so the '
                             'side of the wall does not matter). Per mode the linearised compressible Reynolds '
                             'equation div(H^3 / (12 mu_eff) grad p) - (g + j omega H / p_a) p = j omega w (g: the '
                             'leak through the etch holes of perforation) is solved on the '
                             "footprint elements (holes excluded) with the membrane's own elements and order, w the "
                             'mode shape (peak 1 m), p = 0 on vented edges, no flux on sealed ones. Columns per mode: '
                             f'resonance_number, frequency [Hz], effective_mass [kg], {_GAS_COLUMNS_TEXT}; extras area '
                             '[m^2], gap [m], film_elements, vent_edges. Complex modes (PML, loss) use Re omega and '
                             'm_eff = Re(w^H M w). On a half model (mirror faces) c, k and m_eff are those of the '
                             'drawn part, not doubled (gamma_gas and q_gas are unchanged). Refused: Bloch cells '
                             '(model_check overrides it: the film then vents at the cell edges it reaches), a '
                             'footprint reaching a PML ring (build error), 1D models.'),
                apply=_apply_squeeze_film, result=_squeeze_film_result, validate=_validate_squeeze_film,
                memory_estimate=_squeeze_film_memory, grids=(TRIANGLE_MESH,), result_studies=(EIGENFREQUENCY_STUDY,)),
    FeatureType('port', 'Port', 'boundary_condition', 'boundary', params=_PORT_PARAMS, max_entities=1,
                allow_interior=False, result_kind='xy',
                summary='Ends a straight guide at an outer face (or a section of it) as if it continued forever, and '
                        'can send a guide mode in; reports the power leaving in each mode (frequency response) or '
                        'lets resonances radiate (eigenfrequency: complex frequencies, Q).',
                description="Exact semi-infinite termination of a straight strip guide on one outer face, or on the "
                            'section section_start .. section_end of it (not ringed by a PML; several ports may share '
                            'a face on non-overlapping sections, each a separate outside guide: a section end inside '
                            'the membrane edge is a clamped wall of that guide, and must lie on a mesh node). The '
                            'outside guide continues the port cut unchanged: per port edge its element\'s tension, '
                            'density, loss (and bending stiffness), so the medium may vary across the port. Film: the '
                            'strip modes phi_n(s) of a Lagrange strip of the FE order on the port\'s edge nodes (s '
                            'from the first wall, W the span), int T_ss phi\' v\' - rho_s omega^2 phi v + beta^2 int '
                            'T_nn phi v = 0, Im beta <= 0, numbered by cut-off (propagating first), int |phi_n|^2 = W '
                            '/ 2 (a uniform guide: sin(n pi s / W)); every strip mode is absorbed by the exact '
                            'Dirichlet-to-Neumann map of the strip (mode_count sets the reported and incident modes); '
                            'incident_mode m > 0 adds the load of A phi_m entering. T_nn > 0 in every port element; '
                            'the film must be free on the whole port between its two ends: a clamped, simply supported '
                            'or mirror face, or a held outline or line along it, is refused (it would reflect all); '
                            'the shear tension_xy is dropped (up to tension_tolerance). A guide wall on a window face '
                            'with the symmetry feature (and no hold) is free (a uniform guide: sin / cos(k_n s), k_n = '
                            '(n - 1/2) pi / W, the modes 2n - 1 of the unfolded guide of width 2 W); symmetry on both '
                            'walls is refused. With a mirror (symmetry / antisymmetry) wall, incident modes are '
                            'numbered on the unfolded guide and powers are those of the unfolded guide (x 2 per mirror '
                            "wall; fractions unchanged). Result 'xy' vs frequency [Hz]: per mode the outgoing b_n = "
                            'a_n - A delta_nm at the face (mode_<n>_re / _im / _abs [m], _phase [rad]), power_<n> = '
                            '(omega / 2) Re(beta_n int T_nn |phi_n|^2) |b_n|^2 [W], power_fraction_<n> = power_<n> / '
                            'incident_power (the incident power of every port; NaN without one), incident_power [W] '
                            "and port_incident_power (this port's own) [W]; lossless, the outgoing powers of all ports "
                            'sum to the incident power. Eigenfrequency study (one target_frequency > 0, search '
                            'nearest): the resonances of K + Z(omega) - omega^2 M = 0 with the port terms Z at their '
                            'own complex omega (seeded with Z frozen at the target, refined by residual inverse '
                            'iteration: physics/membrane/port_resonances.py), so frequency, Q and decay include the '
                            'radiation through the ports; incident modes are ignored. Extras: tension_spread (spread '
                            'of T_nn across the port, relative), tension_tolerance, medium_warning (\'\' unless a '
                            'shear above 1e-6 was accepted), section ([start, end] [m] of the guide), free_walls ([at s '
                            '= 0, at s = W]; None before a solve), mirror_walls (+1 symmetry, -1 antisymmetry, None per '
                            'wall), sector_modes / sector_signs (unfolded number and sign of each half mode: symmetry wall 2k - 1, '
                            'antisymmetry wall 2k, signed (-1)^(k-1) / (-1)^k with the wall at s = 0) and '
                            'sector_drive_scale, for the parity_sectors combination (Results.sector_result(..., '
                            'combined=True): unfolded modes, recomputed powers and fractions). Plate port '
                            '(bending_stiffness > 0 in every port element; per element D and plate_poisson_ratio): '
                            "the guide modes per frequency from a Hermite cubic strip on the port's edge nodes (walls "
                            'from the holds: clamped face / outline w and dw/ds, simply_supported / antisymmetry w, '
                            'symmetry dw/ds, an unheld face or hole outline free, a section end inside the membrane '
                            'edge clamped), the quadratic eigenproblem in beta^2 solved densely, Im beta <= 0, numbered by cut-off (Re beta^2 descending), peak |w| '
                            '1 with the first lobe positive; all are absorbed by the exact strip Dirichlet-to-Neumann '
                            'map (V_n against w, M_nn against dw/dn) on every quadratic dof of the port elements; '
                            'power_<n> = (omega / 2) Im(V_n conj(w) + M_n conj(dw/dn)) (lossless: exact balance). Extras '
                            'plate_walls (None for a film port); sector_modes / sector_signs None (a plate port on a '
                            'guide ending on a mirror face is refused under parity_sectors); mirror walls still double '
                            'the powers. A half model works with ports in both studies: with the symmetry feature on '
                            'the centre line it halves the mesh but holds only the even modes (antisymmetry: only the '
                            'odd ones; a second run gives the others). Per-port decay rates of a resonance: '
                            'resonance_table; S matrix between all ports: sparameters.',
                apply=_apply_port, result=_port_feature_result, validate=_validate_port, grids=(TRIANGLE_MESH,),
                result_studies=(FREQUENCY_RESPONSE_STUDY,), effect_elsewhere=PORT_EFFECTS),
    FeatureType('mode_projection', 'Mode projection', 'monitor', None, params=_PROJECTION_PARAMS, result_kind='xy',
                summary='Splits the vibration of a straight guide into its guide modes along the guide, for the '
                        'shown solution and, in a frequency response, for every frequency.',
                description='a_n(p) = (2 / W) int w(p, s) sin(n pi (s - cross_start) / W) ds at points positions p '
                            'from start to end along guide_axis, s across from cross_start to cross_end (W their '
                            "distance; a wall on a symmetry face is free: the port's half-guide profiles, extra "
                            'free_walls). With bending_stiffness (plate): a_n(p) is the least-squares fit of w(p, s) '
                            'across the guide by the displacement shapes (peak |w| 1) of the first mode_count plate '
                            'strip modes by cut-off at the frequency of the solution (Re omega of a resonance), from '
                            'a Hermite strip on the projection segments with the medium of the elements on the cut '
                            '(walls by the window face they lie on, else clamped; extra plate_walls, free_walls None, '
                            'sector_modes None: numbered on the drawn guide); the fit depends on mode_count where '
                            'other modes are present (near sources). Composite Gauss, sample points located once at build (a point outside the '
                            "mesh is a build error). Result 'xy' vs position [m] of the shown solution (resonance or "
                            'last frequency): mode_<n>_re / _im / _abs [m], _phase [rad]; a two_wave_fit or two_exp_fit '
                            'of mode_1_re gives beta or kappa. A frequency_response run also records a_n(p) at every '
                            'frequency (whatever the snapshots setting; host 16 B x points x mode_count per '
                            'frequency): extras frequencies [Hz] (ascending, a repeated frequency replaces its row) '
                            'and frequency_series {mode_<n>_re / _im / _abs / _phase: (n_frequencies, points) array} '
                            "(results.npz result/<physics>.<feature>/frequency_series/<name>). result_axis 'frequency': "
                            "result 'xy' vs those frequencies: mode_<n>_power = the mean of |a_n|^2 over the sampled "
                            'positions in average_start .. average_end [m^2] (insensitive to standing-wave ripple), '
                            'mode_<n>_rms its root [m], total_power the sum [m^2]; extras average_window [m], '
                            'average_points, averaged_series {mode_<n>_re / _im: (n_frequencies, averaged points)}; an '
                            'error before a frequency_response run. Output / input ratio: a derived curve dividing the '
                            'mode_<n>_power of two projections. Extras mirror_walls / sector_modes / sector_signs as '
                            'the port.',
                apply=_apply_mode_projection, result=_mode_projection_result, validate=_validate_mode_projection,
                grids=(TRIANGLE_MESH,)),
    FeatureType('domain_energy', 'Domain energy', 'monitor', 'domain', result_kind='table',
                summary='Lists the kinetic and strain energy in each selected domain and its share of the whole '
                        'membrane, for the shown resonance, the latest frequency or the current time.',
                description='Per selected domain (one row each; all: one row): kinetic_energy, strain_energy, '
                            'total_energy [J] and energy_share of the whole membrane (scalar outputs). eigenfrequency: '
                            'the selected resonance scaled to 1 m peak, frequency_response: the latest frequency (cycle '
                            'averages 1/4 omega^2 w^H M_D w, 1/4 Re w^H K_D w), time_dependent: the latest step (1/2 v M_D '
                            'v, 1/2 w K_D w). M_D, K_D: the forms of the domain alone (one extra assembly per domain, '
                            'kept until the system changes; plate interior-penalty edges on the domain outline count '
                            'half to each side; a port or PML ring outside the domain takes no share). Extras '
                            'total_energy, time.',
                apply=_apply_domain_energy, result=_domain_energy_result, grids=_GRIDS),
) + TRANSIENT_FEATURES + (SPARAMETERS_FEATURE, STEADY_STATES_FEATURE) + ELECTRODE_FEATURES

_FIELD_INFOS = tuple(MEMBRANE_FIELD_INFOS.values())
_STATE_FIELD_INFOS = tuple(MEMBRANE_FIELD_INFOS[name] for name in STATE_FIELD_NAMES)

_DESCRIPTION = (
    'Tensioned film, optionally with plate bending (a tensioned Kirchhoff plate), time-harmonic (exp(+j omega t)): D '
    '(1 + j eta) del^4 w - div(T (1 + j eta) grad w) - rho_s omega^2 w = p, w the out-of-plane displacement [m], T the '
    'tension tensor [[tension_xx, tension_xy], [tension_xy, tension_yy]] (material + coupled_tension_* slots), D = '
    'bending_stiffness, rho_s = areal_density, eta = loss_factor (bending_loss_factor adds to it in the '
    'bending term, or as closed-form edge and curvature terms of a film without plate elements), p the '
    'pressure load. Waves travel at c = sqrt(T / '
    'rho_s). 2D models on triangles (complex Lagrange P2 / P1; with D the C0 interior penalty plate form on P2, clamps '
    'holding dw/dn = 0 weakly); 1D models on line elements over the cells (Hermite cubic with D): a string / plate '
    'strip, a ribbon whose width varies (ribbon_width), or the cross-section of a guide along y with axial_wavenumber. An element with no tension, areal_density or '
    'bending_stiffness is a hole (its outline a free edge); edges are free unless held. eigenfrequency: resonances by '
    "shift-invert (role 'eigen'; factorization 'auto': cudss on the gpu backend on triangles with nvmath-python, "
    'superlu if cuDSS refuses the pencil, else host superlu); complex omega, Im > 0 decays, Q = Re omega / (2 Im omega) from the loss factor and the '
    'PML; one snapshot per resonance labelled "resonance k: f = <Hz> Hz[, Q = ...]", scaled to 1 m real at its peak '
    'dof. frequency_response: one complex sparse factorisation per frequency by the linear role (cuDSS on the gpu '
    "backend, triangles only, its plan kept over the sweep; back_end 'auto': cudss_mixed there with nvmath-python, "
    'pardiso on the cpu backend with pydiso from 1e5 unknowns, else host SuperLU; ~1e6 unknowns practical, 2e6 '
    'refused, also for MUMPS / PARDISO); one snapshot per '
    'frequency (study setting snapshots). nonlinear_vibration: every steady state of a film that stretches '
    '(sheet_youngs_modulus) over the drive or the frequency, table feature steady_states. An electrode (capacitive drive, '
    'gate voltage, tuning, pull-in of a conducting film) or a static_pressure deflects the film: eigenfrequency and '
    'frequency_response are then those of small motion about the shape at rest, nonlinear_vibration the steady states about it '
    'to the third order in w; electrostatic_pull_in: voltage over deflection. '
    'Fields nodal on triangles, at cell centres in 1D; state() holds w_re / w_im '
    '/ w_abs per element (1D: per cell).')

_SCALARS_HELP = ('time_dependent: kinetic_energy 1/2 v^T M v, strain_energy 1/2 w^T K w, total_energy their sum, '
                 'work_done int f . v dt of the loads and port drives, dissipated_energy work_done - (total_energy - '
                 'total at the start) (rayleigh damping and absorbing rings), all of the latest step [J]. '
                 'eigenfrequency (selected resonance, 1 m peak) / frequency_response (latest frequency): cycle '
                 'averages kinetic_energy 1/4 omega^2 w^H M w, strain_energy 1/4 Re w^H K w, total_energy, and '
                 'effective_mass w^H M w / max |w|^2 [kg]; NaN where a study does not define a value. 1D models per m '
                 'along y (with ribbon_width: of the ribbon).')

_UNSET_VALUES = (UnsetValue(
    'loss', ('loss_factor',),
    'the film is not damped there, so the Q factor and the amplitude at a resonance leave it out',
    'Set loss_factor (about 1 / Q of the film); 0 says that no loss is meant.',
    instead=('rayleigh_alpha', 'rayleigh_beta', 'bending_loss_factor'),
    level=lambda vctx, physics_spec, settings_values: '' if vctx.study_type == TIME_DEPENDENT_STUDY else 'warning',
    concerns=lambda vctx, material, properties, poles: evaluates_to(
        properties.get('areal_density'), vctx.parameters, lambda value: value > 0.0), solved_only=True),)

MEMBRANE = PhysicsType(
    name=MEMBRANE_TYPE_NAME,
    label='Membrane',
    default_instance_name='membrane',
    family='',
    group='structural',
    spaces_2d=('planar',),
    description=_DESCRIPTION,
    summary='Vibrations of a thin tensioned film such as a silicon nitride membrane or a string, with optional '
            'bending stiffness: its resonance frequencies and quality factors, the bands of a periodic film, or its '
            'response to a pressure, force or guided wave at a list of frequencies.',
    settings=_SETTINGS,
    features=_FEATURES,
    material_properties=_MATERIAL_PROPERTIES,
    unset_values=_UNSET_VALUES,
    material_schema=dict(MEMBRANE_SCHEMA),
    optional_material_schema=dict(OPTIONAL_MEMBRANE_SCHEMA),
    state_fields=_STATE_FIELD_INFOS,
    output_fields=_FIELD_INFOS,
    source_slots=_SLOT_DOCS,
    supported_studies=(EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, TIME_DEPENDENT_STUDY,
                       NONLINEAR_VIBRATION_STUDY, ELECTROSTATIC_PULL_IN_STUDY),
    default_study={'type': EIGENFREQUENCY_STUDY},
    steps_in_time=steps_in_time,   # time_dependent: dt_limit = time_step
    scalar_outputs=lambda settings_values, physics_spec: MEMBRANE_SCALARS,
    scalar_outputs_help=_SCALARS_HELP,
    create=_create,
    validate=_validate_membrane,
    domain_requirements=_domain_requirements,
    solved_materials=_film_materials,
    pairs_solved_sides=True,   # solver_fem ties the active dof map (fem.dofs.bloch_masters)
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    dimensions=(1, 2),
    # 'eigen' also in frequency_response (the modes of sweep_method 'modal', the window) and nonlinear_vibration (the
    # resonance the drive frequency is counted from); 'auto' = cudss on triangles (gpu): host
    # SuperLU of a 2D P2 film is far denser than its tensor heuristic (e6 segment: 5.3 GiB, 309 s at 5e5 dofs vs 2 s
    # cuDSS at 2e5 in e7)
    solver_roles={'linear': MEMBRANE_LINEAR_ROLE,
                  'eigen': eigen_role((EIGENFREQUENCY_STUDY, *_DRIVEN_STUDIES),
                                      auto_factorizations={TRIANGLE_MESH: 'cudss'})},
    backends=('gpu', 'cpu'),   # host scipy solves either way; state arrays on the Domain's xp
    grids=_GRIDS,
    removed_material_properties=REMOVED_MATERIAL_PROPERTIES,
    mesh_method=_mesh_method,
    resonance_window_grids=_GRIDS,
    frequency_sweep_methods=('direct', 'adaptive', 'modal'),
    eigen_searches=('nearest', 'targets', 'band'),
)


def _selftest_cases():
    """The membrane SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests import MEMBRANE_SELFTEST_CASES
    from .selftests_beam_spot import MEMBRANE_BEAM_SPOT_CASES
    from .selftests_electrode import MEMBRANE_ELECTRODE_CASES
    from .selftests_parity_sectors import MEMBRANE_PARITY_SECTOR_CASES
    from .selftests_plate_pml import MEMBRANE_PLATE_PML_CASES
    from .selftests_plate_ports import MEMBRANE_PLATE_PORT_CASES
    from .selftests_port_numeric import MEMBRANE_PORT_NUMERIC_CASES
    from .selftests_reduced_sweep import MEMBRANE_REDUCED_SWEEP_CASES
    from .selftests_squeeze_film import MEMBRANE_SQUEEZE_FILM_CASES
    from .selftests_transient import MEMBRANE_TRANSIENT_CASES
    return (MEMBRANE_SELFTEST_CASES + MEMBRANE_SQUEEZE_FILM_CASES + MEMBRANE_REDUCED_SWEEP_CASES
            + MEMBRANE_PARITY_SECTOR_CASES + MEMBRANE_PLATE_PML_CASES + MEMBRANE_PLATE_PORT_CASES
            + MEMBRANE_PORT_NUMERIC_CASES + MEMBRANE_BEAM_SPOT_CASES + MEMBRANE_TRANSIENT_CASES
            + MEMBRANE_ELECTRODE_CASES)


def register(registry):
    """The membrane type, then the selftest loader."""
    registry.register_physics(MEMBRANE)
    registry.register_selftests(_selftest_cases)
