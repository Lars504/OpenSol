"""Model-layer definition of the 'magnetic_fields_transient' physics type (planar 2D time-domain magnetics with eddy
currents, Jiles-Atherton hysteresis, stranded coils driven by a current waveform or an external circuit, applied
tangential fields; settings, material vocabulary, validation, estimates, scalars) and its selftest loader; registered
through definition.py. The create builds MagneticTransientFEMPhysics (solver_transient_fem.py). Imports no cupy at
module level."""
import math

from ...core import time_estimate as te
from ...core.constants import TRIANGLE_MESH
from ...core.memory_estimate import (COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES, FLOAT32_BYTES, FLOAT64_BYTES,
                                     INT64_BYTES, MemoryEstimate, host_lu_bytes)
from ...core.mirror import mirror_faces
from ...fem.diffusion import FEM_FILL_FACTOR, lagrange_entries_per_dof, painted_fraction
from ...model.expressions import ExpressionError, compile_expression, error_message
from ...model.definition_helpers import (MAGNETIC_AC_DIRECT_BACK_ENDS, element_term_ops, face_conflicts,
                                         linear_solver_cudss, numpy_calls, plain_number, possible_material_names,
                                         reports_model_checks, selected_material_data, validate_points_inside)
from ...model.schema import TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, PhysicsType, feature_path
from ...solvers.direct_estimates import SPLU_LIMIT_UNKNOWNS, SPLU_WARN_UNKNOWNS
from ...solvers.roles import SolverRole
from ...solvers.sparse_direct import RECYCLE_MAX_ITERATIONS, expected_back_end, scipy_available
from ..circuit_feature import external_circuit_feature, validate_circuit_drive
from ..harmonic_direct import RECYCLED_ITEM, cudss_ldlt_estimate_items, host_ldlt_factor_items
from .definition_ac import MAGNETIC_AC_MATERIAL_PROPERTIES
from .definition_core_loss import CORE_LOSS_SCALARS_HELP, core_loss_feature, core_loss_scalar_names
from .definition_magnetostatics import MAGNETOSTATICS_MATERIAL_PROPERTIES
from .hysteresis import MAX_SUBSTEP_FRACTION
from .materials import MAGNETIC_TRANSIENT_SCHEMA, OPTIONAL_MAGNETIC_TRANSIENT_SCHEMA, REMANENCE_ARRAYS
from .renderer import MAGNETIC_TRANSIENT_FIELD_INFOS

MAGNETIC_TRANSIENT_TYPE_NAME = 'magnetic_fields_transient'   # = selftests_transient.TRANSIENT_TYPE_NAME
_GRIDS = (TRIANGLE_MESH,)
_FACE_FEATURES = frozenset({'magnetic_insulation', 'perfect_magnetic_conductor', 'magnetic_field'})
# The 'linear' job: one symmetric factor per Newton operator (circuit.RecycledFactor: LDL^T, a changed operator first
# recycled by GMRES on the old factor); Automatic on the gpu backend with nvmath-python a double cuDSS factor.
MAGNETIC_TRANSIENT_LINEAR_ROLE = SolverRole('general', 'sparse_direct', precisions=('double',),
                                            setting_choices={'back_end': MAGNETIC_AC_DIRECT_BACK_ENDS},
                                            auto_back_ends={TRIANGLE_MESH: 'cudss'})
_WAVEFORMS = ('sine', 'constant')
_WAVEFORM_LABELS = (('sine', 'Sine'), ('constant', 'Step (constant from t = 0)'))
NEWTON_ITERATIONS_GUESS = 4   # Newton iterations per step of a hysteretic model (uncalibrated)
MOTION_ITERATIONS_GUESS = 3   # field solves per step of a dynamic rotor's angle loop (secant; uncalibrated)
RECYCLED_GMRES_ITERATIONS_GUESS = 3   # GMRES iterations on the old host factor per changed operator (uncalibrated)
REFACTORED_SHARE_GUESS = 0.5          # share of the changed operators that refactorise the host factor (uncalibrated)
JA_STEPS_PER_PERIOD_GUESS = 50        # time steps per excitation period without a sine drive (the time_step help)
_LOAD_NAMES = ('omega', 'theta')   # besides t and the parameters, the load torque may use these (rad/s, rad)
_DYNAMIC = (('motion', ('dynamic',)),)


# ---- settings ----
_SETTINGS = (
    Param('time_step', 'float', 1e-4, label='Time step', unit='s', min=0.0, min_exclusive=True,
          help='Backward-Euler step (dt_limit). First order: keep it well below the waveform period (50 steps per '
               'period or more for hysteresis loops) and the eddy-current time mu sigma L^2 of interest. Hysteretic '
               'elements integrate Jiles-Atherton in sub-increments of 2e-3 mu0 Ms; a step needing more than 20000 '
               '(|dB| > 40 mu0 Ms) raises.',
          tip='Length of one time step. Use at least 50 steps per period of the excitation.'),
    Param('thickness', 'float', 1.0, label='Thickness', unit='m', min=0.0, min_exclusive=True,
          help='Out-of-plane length of the planar model: coil flux linkages, voltages and resistances, energies and '
               'losses are for this length (1 m: per metre).',
          tip='Depth of the device out of the drawing plane; sets coil voltages, resistances and losses.'),
    Param('nonlinear_tolerance', 'float', 1e-6, label='Newton tolerance', unit='1', min=0.0, min_exclusive=True,
          max=1e-2,
          help='Relative change of A between Newton iterations that ends a step (hysteretic models only; a linear '
               'model solves each step once).',
          tip='Accuracy of each nonlinear step; keep the default.'),
    Param('nonlinear_max_iterations', 'int', 50, label='Newton iteration limit', unit='1', min=1,
          help='A step that has not converged by then stops the run (error): use a smaller time_step.',
          tip='Most Newton iterations per step before the run stops with an error.'),
)


# ---- material vocabulary (the magnetostatics mu_dc Params, the AC sigma_dc Params, the Jiles-Atherton set) ----
def _ja_param(name, label, unit, maximum, help_text, tip):
    return Param(name, 'float', None, label=label, unit=unit, min=0.0, max=maximum, help=help_text, tip=tip,
                 optional=True, expands_to=(name,))


_JA_HELP = ('Inverse Jiles-Atherton model (hysteresis.py, component-wise along x and y); an element is hysteretic '
            'where ja_ms > 0 and then ignores mu_dc. ')
_MATERIAL_PROPERTIES = (
    *MAGNETOSTATICS_MATERIAL_PROPERTIES[:3],   # mu_dc, mu_dc_xx, mu_dc_yy (the magnetostatics Param objects)
    *(param for param in MAGNETIC_AC_MATERIAL_PROPERTIES if param.name in ('sigma_dc', 'sigma_dc_xx', 'sigma_dc_yy')),
    _ja_param('ja_ms', 'Jiles-Atherton saturation magnetisation', 'A/m', None,
              _JA_HELP + 'Ms: mu0 Ms is the saturation polarisation (electrical steel ~1.6e6, ferrite ~3e5). Needs '
                         'ja_a, ja_k > 0 in the same material; ja_c and ja_alpha default to 0.',
              'Saturation magnetisation of the hysteresis model; empty means no hysteresis (linear mu_dc).'),
    _ja_param('ja_a', 'Jiles-Atherton anhysteretic shape', 'A/m', None,
              _JA_HELP + 'a: width of the anhysteretic curve Ms L(He / a); needs ja_alpha ja_ms / 3 < ja_a.',
              'Field scale of the anhysteretic magnetisation curve.'),
    _ja_param('ja_k', 'Jiles-Atherton pinning', 'A/m', None,
              _JA_HELP + 'k: domain-wall pinning, about the coercive field.',
              'Pinning strength; roughly the coercive field of the loop.'),
    _ja_param('ja_c', 'Jiles-Atherton reversibility', '1', 1.0,
              _JA_HELP + 'c in [0, 1): reversible share of the magnetisation change.',
              'Share of reversible magnetisation, 0 to below 1.'),
    _ja_param('ja_alpha', 'Jiles-Atherton coupling', '1', 1.0,
              _JA_HELP + 'alpha in [0, 1): inter-domain coupling of the effective field He = H + alpha M.',
              'Inter-domain coupling; small, typically 1e-4 to 1e-3.'),
    # permanent magnets (the magnetostatics Param objects): H = nu (B - B_r) in linear elements, a load only
    *(param for param in MAGNETOSTATICS_MATERIAL_PROPERTIES if param.name in REMANENCE_ARRAYS),
)
_OPERATOR_PROPERTY_NAMES = tuple(param.name for param in _MATERIAL_PROPERTIES if param.name not in REMANENCE_ARRAYS)


# ---- feature callbacks ----
def _waveform_params(waveform_visible_if=()):
    """waveform (visible per waveform_visible_if), frequency and phase (visible for the sine)."""
    sine = (('waveform', ('sine',)),)
    return (Param('waveform', 'choice', 'sine', label='Waveform', choices=_WAVEFORMS, choice_labels=_WAVEFORM_LABELS,
                  visible_if=waveform_visible_if,
                  help="'sine': amplitude sin(2 pi f t + phase); 'constant': the amplitude from t = 0+ (a step).",
                  tip='Time dependence of the excitation.'),
            Param('frequency', 'float', 50.0, label='Frequency', unit='Hz', min=0.0, visible_if=sine,
                  help='Of the sine waveform.', tip='Frequency of the sine excitation.'),
            Param('phase', 'float', 0.0, label='Phase', unit='deg', visible_if=sine,
                  help='Of the sine waveform.', tip='Phase of the sine excitation in degrees.'))


def _apply_natural(ctx, solver, feature_spec, values, selection):
    solver.set_natural(ctx.boundary_edges(selection.entities))
    return None


def _apply_insulation(ctx, solver, feature_spec, values, selection):
    solver.set_insulation(ctx.boundary_edges(selection.entities))
    return None


def _apply_field(ctx, solver, feature_spec, values, selection):
    if selection.objects:
        raise ValueError(f"magnetic_field '{feature_spec.name}' needs outer window faces, got objects "
                         f"{', '.join(selection.objects)}")
    sides = {side: ctx.boundary_edges([side]) for side in selection.outer_faces}
    return solver.add_field_boundary(feature_spec.name, sides, values['H_x'], values['H_y'], values['waveform'],
                                     values['frequency'], values['phase'])


def _apply_coil(ctx, solver, feature_spec, values, selection):
    return solver.add_coil(feature_spec.name, ctx.domain_mask(selection.entities), values['turns'],
                           values['direction'], values['current'], values['waveform'], values['frequency'],
                           values['phase'], values['fill_factor'], values['drive'])


COIL_RESULT_COLUMNS = ('current', 'voltage', 'flux_linkage', 'resistance')
_COIL_UNITS = ('A', 'V', 'Wb', 'Ohm')


def _coil_result(session, solver, coil, feature_spec, options):
    """One table row [feature, current, voltage, flux_linkage, resistance] at the latest step."""
    row = (coil.current, coil.voltage, coil.flux_linkage, coil.resistance)
    return {'kind': 'table', 'columns': ['feature', *COIL_RESULT_COLUMNS], 'units': ['', *_COIL_UNITS],
            'rows': [[coil.name, *row]], 'time': solver.time, **dict(zip(COIL_RESULT_COLUMNS, row))}


def _apply_solid_conductor(ctx, solver, feature_spec, values, selection):
    return solver.add_solid_conductor(feature_spec.name, ctx.domain_mask(selection.entities), values['drive'],
                                      values['current'], values['voltage'], values['waveform'], values['frequency'],
                                      values['phase'])


CONDUCTOR_RESULT_COLUMNS = ('current', 'voltage', 'resistance')
_CONDUCTOR_UNITS = ('A', 'V', 'Ohm')


def _conductor_result(session, solver, conductor, feature_spec, options):
    """One table row [feature, current, voltage, resistance = thickness / int sigma dA] at the latest step."""
    row = (conductor.current, conductor.voltage, solver.thickness / conductor.conductance)
    return {'kind': 'table', 'columns': ['feature', *CONDUCTOR_RESULT_COLUMNS], 'units': ['', *_CONDUCTOR_UNITS],
            'rows': [[conductor.name, *row]], 'time': solver.time, **dict(zip(CONDUCTOR_RESULT_COLUMNS, row))}


def _point_of(ctx, feature_spec, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"'{feature_spec.name}' needs exactly one point object, got {len(selection.objects)}")
    return ctx.point(selection.objects[0])


def _apply_probe(ctx, solver, feature_spec, values, selection):
    return solver.add_probe_at(_point_of(ctx, feature_spec, selection), values['component'])


def _probe_result(session, solver, probe, feature_spec, options):
    from ...core.monitors import probe_result   # lazy: core.monitors imports cupy
    return probe_result(probe, unit=MAGNETIC_TRANSIENT_FIELD_INFOS[probe.field_component].unit)


def _apply_bh_loop(ctx, solver, feature_spec, values, selection):
    return solver.add_bh_loop(_point_of(ctx, feature_spec, selection), values['axis'])


def _bh_loop_result(session, solver, loop, feature_spec, options):
    """'xy': x = H [A/m], series B [T] per accepted step (a loop: x is not monotonic), the step times and the loop
    energy density sum (H_k + H_k-1) / 2 (B_k - B_k-1) [J/m^3] from the demagnetised start (over whole cycles the
    hysteresis loss per cycle and volume)."""
    axis = 'xy'[loop.axis]
    return {'kind': 'xy', 'x': list(loop.H), 'x_label': f'H_{axis}', 'x_unit': 'A/m', 'y_label': f'B_{axis}',
            'series': {f'B_{axis}': list(loop.B)}, 'series_units': {f'B_{axis}': 'T'}, 'time': list(loop.times),
            'loop_energy_density': loop.loop_energy_density()}


def _load_torque(parameters, text):
    """load(t, omega, theta) -> T_load [N m] of the load_torque expression (parameters, t, omega, theta)."""
    expression = compile_expression(str(text))
    namespace = dict(parameters)

    def load(time, omega, theta):
        namespace.update(t=time, omega=omega, theta=theta)
        return float(expression.evaluate(namespace))
    return load


def _apply_moving_band(ctx, solver, feature_spec, values, selection):
    motion = {'motion': values['motion']}
    if values['motion'] == 'dynamic':
        motion.update(inertia=values['inertia'], damping=values['damping'],
                      load=_load_torque(ctx.parameters, values['load_torque']),
                      angle_tolerance=values['angle_tolerance'], max_iterations=values['motion_max_iterations'])
    return solver.add_moving_band(feature_spec.name, (values['centre_x'], values['centre_y']), values['inner_radius'],
                                  values['outer_radius'], values['speed'], values['initial_angle'],
                                  values['harmonics'], **motion)


def _band_result(session, solver, band, feature_spec, options):
    """'xy': x = step times [s], series torque [N m] on the rotor about +z, the rotor angle [deg] and speed [rpm];
    the mechanical bookkeeping [J] of the latest step."""
    return {'kind': 'xy', 'x': list(band.times), 'x_label': 't', 'x_unit': 's', 'y_label': 'torque',
            'series': {'torque': list(band.torques), 'angle': list(band.angles), 'speed': list(band.speeds)},
            'series_units': {'torque': 'N m', 'angle': 'deg', 'speed': 'rpm'},
            'mechanical_work': band.mechanical_work, 'kinetic_energy': band.kinetic_energy,
            'friction_energy': band.friction_energy, 'load_energy': band.load_energy}


def _validate_band(vctx, physics_spec, feature_spec, values):
    """inner_radius < outer_radius (literal values), one enabled moving_band per physics (several bands are refused),
    a dynamic rotor's load_torque expression (names: parameters, t, omega, theta; a parameter named omega / theta is
    an error)."""
    issues = []
    if values.get('motion') == 'dynamic':
        path = feature_path(physics_spec, feature_spec)
        clashes = sorted(set(_LOAD_NAMES) & set(vctx.parameters))
        if clashes:
            issues.append(Issue('error', path, f"parameter(s) {', '.join(clashes)} shadow the load_torque variables "
                                               'omega / theta: rename them'))
        try:
            compile_expression(str(values.get('load_torque', '0'))).check_names(
                set(vctx.parameters) | {'t', *_LOAD_NAMES}, 'a load torque may use parameters, t, omega and theta')
        except ExpressionError as error:
            issues.append(Issue('error', path, f'load_torque: {error_message(error)}'))
    inner, outer = values.get('inner_radius'), values.get('outer_radius')
    if isinstance(inner, float) and isinstance(outer, float) and not inner < outer:
        issues.append(Issue('error', feature_path(physics_spec, feature_spec),
                            f'inner_radius {inner:g} m must be below outer_radius {outer:g} m'))
    bands = [feature.name for feature in physics_spec.features if feature.enabled and feature.type == 'moving_band']
    if len(bands) > 1 and feature_spec.name == bands[0]:
        issues.append(Issue('error', feature_path(physics_spec, feature_spec),
                            f"{len(bands)} moving_band features ({', '.join(bands)}): one per physics"))
    return issues


# ---- validation (CPU only) ----
def _unknowns(mesh) -> int:
    """P1 dofs of a TriangleMeshEstimate (nodes; held dofs not taken out)."""
    return int(mesh.n_nodes)


def _sets_ja(properties) -> bool:
    return properties.get('ja_ms') not in (None, 0, 0.0)


def _validate_transient(vctx, physics_spec, settings_values):
    """Mirror planes (error), face conflicts, scipy, a cusolver_qr node (error), the host direct size limits; once per
    model the Jiles-Atherton completeness of each material that sets ja_ms and a remanence beside it (errors)."""
    path = ('physics', physics_spec.name)
    issues = []
    if mirror_faces(vctx.spec, physics_spec.name):
        issues.append(Issue('error', path, f'{MAGNETIC_TRANSIENT_TYPE_NAME} does not unfold over model mirror planes '
                                           '(a symmetry face of another physics): draw the whole model'))
    issues.extend(face_conflicts(vctx, physics_spec, _FACE_FEATURES, path))
    if reports_model_checks(vctx, physics_spec, MAGNETIC_TRANSIENT_TYPE_NAME):
        for name, properties, _ in selected_material_data(vctx.spec):
            if _sets_ja(properties):
                missing = [key for key in ('ja_a', 'ja_k') if properties.get(key) in (None, 0, 0.0)]
                if missing:
                    issues.append(Issue('error', ('materials', name), f"sets ja_ms but not {', '.join(missing)} "
                                                                      '(> 0): the Jiles-Atherton model is incomplete'))
                if any(properties.get(key) not in (None, 0, 0.0) for key in REMANENCE_ARRAYS):
                    issues.append(Issue('error', ('materials', name), 'sets both ja_ms and a remanence: a hysteretic '
                                                                      'permanent magnet is not modelled (remove one)'))
    if not scipy_available():
        issues.append(Issue('error', path, f'{MAGNETIC_TRANSIENT_TYPE_NAME} assembles on the host with scipy: pip '
                                           'install scipy'))
        return issues
    resolved = (vctx.solvers(physics_spec) or {}).get('linear')
    if resolved is not None and resolved.values.get('back_end') == 'cusolver_qr':
        issues.append(Issue('error', path, f"linear solver '{resolved.node}': {MAGNETIC_TRANSIENT_TYPE_NAME} "
                                           'factorises host matrices: use a host direct or cuDSS back end, or '
                                           'Automatic'))
    mesh = vctx.mesh
    if mesh is not None and mesh.kind == TRIANGLE_MESH and not linear_solver_cudss(vctx.solvers(physics_spec)):
        unknowns = _unknowns(mesh)
        if unknowns > SPLU_LIMIT_UNKNOWNS:
            issues.append(Issue('error', path, f'{unknowns:,} unknowns exceed the {SPLU_LIMIT_UNKNOWNS:,} limit of the '
                                               'host direct solver: coarsen the mesh or run on the gpu with cuDSS'))
        elif unknowns > SPLU_WARN_UNKNOWNS:
            issues.append(Issue('warning', path, f'{unknowns:,} unknowns: every hysteretic Newton iteration '
                                                 'refactorises (or recycles) a host factor of many GB'))
    return issues


# ---- physics factory, estimates ----
def _create(ctx, physics_spec, values):
    """MagneticTransientFEMPhysics with the build's 'linear' runtime; model mirror planes are refused."""
    if mirror_faces(ctx.spec, physics_spec.name):
        raise ValueError(f"{MAGNETIC_TRANSIENT_TYPE_NAME} '{physics_spec.name}' does not unfold over model mirror "
                         'planes')
    from .solver_transient_fem import MagneticTransientFEMPhysics   # lazy: the solver imports cupy
    return MagneticTransientFEMPhysics(ctx.domain, values['time_step'], thickness=values['thickness'],
                                       nonlinear_tolerance=values['nonlinear_tolerance'],
                                       nonlinear_max_iterations=values['nonlinear_max_iterations'],
                                       host_solver=ctx.solvers(physics_spec.name)['linear'])


_N_FIELDS = 9          # solver_transient_fem.TRANSIENT_FIELD_NAMES
_CSR_COPIES = 6        # host CSR copies: stiffness, mass, their sum, the free rows, the free block, the complex cast
_JA_ARRAYS = 40        # float64 (n, 2) arrays per hysteretic element of one Jiles-Atherton evaluation (state, trial,
                       # sub-increment temporaries; uncalibrated)
_BAND_COPIES = 4       # complex CSR copies of the band block: pattern, slots, kept and turned values, factor input


def _memory_estimate(settings_values, mesh, context):
    """Host: the CSR copies of one Newton operator, the factor (complex SuperLU on the FEM heuristic; MUMPS / PARDISO
    scaled; cuDSS: harmonic_direct.cudss_ldlt_items), the element integrals, A and loads, the element results, the
    Jiles-Atherton state where a material sets ja_ms (all elements counted); device: the float32 element state
    (uncalibrated)."""
    dofs = _unknowns(mesh)
    elements = int(mesh.n_elements)
    entries = int(round(lagrange_entries_per_dof(mesh, 1) * dofs))
    factor_items = host_ldlt_factor_items(context, 'SuperLU L + U factors (complex128, FEM heuristic, uncalibrated)',
                                          FEM_FILL_FACTOR * host_lu_bytes(dofs), dofs, entries)
    hysteretic = context.material_sets('ja_ms')
    built_items = (('host matrices (CSR copies)', _CSR_COPIES * COMPLEX128_CSR_ENTRY_BYTES * entries),
                   ('element integrals and dof maps (host)', (3 + 6 + 2) * FLOAT64_BYTES * elements
                    + 3 * INT64_BYTES * elements),
                   ('A, loads and Newton vectors (host)', 10 * FLOAT64_BYTES * dofs + 2 * COMPLEX128_BYTES * dofs),
                   ('element results and materials (host float64)', (_N_FIELDS + 10) * FLOAT64_BYTES * elements),
                   ('loss window of the heat port (host float64)', FLOAT64_BYTES * elements))
    conductors = sum(1 for feature in context.physics_spec.features
                     if feature.enabled and feature.type == 'solid_conductor')
    if conductors:   # a coupling vector each, the bordered copy of the free block
        built_items += (('solid-conductor coupling vectors and the bordered matrix (host)',
                         conductors * FLOAT64_BYTES * dofs + COMPLEX128_CSR_ENTRY_BYTES * (entries + 2 * conductors
                                                                                           * dofs)),)
    if any(context.material_sets(name) for name in REMANENCE_ARRAYS):
        built_items += (('remanent field nu B_r (host float64)', 2 * FLOAT64_BYTES * elements),)
    if hysteretic:
        built_items += (('Jiles-Atherton state and evaluation (host float64)',
                         _JA_ARRAYS * 2 * FLOAT64_BYTES * elements),)
    if any(feature.enabled and feature.type == 'core_loss' for feature in context.physics_spec.features):
        # window sums (3), 2 x 16 projection extremes, 8 parameters, 3 densities per element (all elements counted)
        built_items += (('core-loss windows (host float64, all elements counted)', 46 * FLOAT64_BYTES * elements),)
    for band in _moving_bands(context):   # the dense block's pattern and value copies, the field basis matrices
        inner, outer, annulus_elements, harmonics = _band_counts(band, mesh, context)
        built_items += (('moving-band dense block (host, uncalibrated)',
                         int(_BAND_COPIES * COMPLEX128_CSR_ENTRY_BYTES * (inner + outer) ** 2)),
                        ('moving-band field basis (2 x complex128 per band element and harmonic, host)',
                         int(2 * COMPLEX128_BYTES * annulus_elements * harmonics)))
    cudss = cudss_ldlt_estimate_items(context, dofs, entries, _OPERATOR_PROPERTY_NAMES)
    fields = ((f'element fields ({_N_FIELDS} x float32)', _N_FIELDS * FLOAT32_BYTES * elements),)
    return MemoryEstimate.from_items(fields,
                                     host_items=factor_items + built_items, **cudss)


# Host work of the step loop (solver_transient_fem, moving_band, hysteresis), counted from the code: bytes read + written
# by the numpy passes, numpy calls (they bound small meshes); never fitted to seconds
_SOLVE_BYTES_PER_ELEMENT = 700      # _solve_field: gathers, B, H, tangent, the internal force and its scatter
_SOLVE_BYTES_PER_DOF = 200          # _solve_field: residual, right-hand side, update and norms
_SOLVE_NUMPY_CALLS = 80
_OPERATOR_PASSES = 8                # _operator: band sum, row and column restriction, the complex copy of the factor
_OPERATOR_NUMPY_CALLS = 150         # the scipy sparse constructors and their index checks included
_TURNED_BYTES_PER_ENTRY = 56        # _turned_operator: the kept values' copy, the complex copy of the factor
_GMRES_NUMPY_CALLS = 40             # scipy gmres per iteration
_STEP_BYTES_PER_ELEMENT = 1500      # the accepted step's _constitutive and _finish_step: energies, the element fields
_STEP_NUMPY_CALLS = 250
_JA_BYTES_PER_VALUE = 400           # per field component of JilesAtherton.evaluate around its sub-increments
_JA_FLOPS_PER_INCREMENT = 200       # per component and sub-increment: sinh and tanh (~40 each), 6 divisions, ~25 others
_JA_NUMPY_CALLS = 50
_BAND_BLOCK_BYTES_PER_ENTRY = 40    # per entry of the dense block: the turning part and its scatter into kept values
_BAND_FIELD_BYTES = 32              # MovingBand.flux per element and harmonic: the two complex basis matrices


def _moving_bands(context) -> list:
    return [feature for feature in context.physics_spec.features if feature.enabled and feature.type == 'moving_band']


def _band_counts(band, mesh, context) -> tuple:
    """(inner circle nodes, outer circle nodes, annulus elements, harmonics) of a moving_band feature: the built mesh's
    edges on circle objects of its radii, else the circumferences over the mean element edge."""
    def number(name, default):
        value = plain_number(band.params.get(name, default), context.parameters)
        return default if value is None else value
    radii = number('inner_radius', 1e-2), number('outer_radius', 1.1e-2)
    x_low, x_high, y_low, y_high = mesh.extent
    mean_edge = math.sqrt(4.0 / math.sqrt(3.0) * (x_high - x_low) * (y_high - y_low) / int(mesh.n_elements))
    circles = {shape.name: plain_number(shape.params.get('r'), context.parameters) or 0.0
               for shape in context.spec.geometry if shape.kind == 'circle'}
    nodes = []
    for radius in radii:
        built = [mesh.outline_edges[name] for name, circle_radius in circles.items()
                 if mesh.outline_edges.get(name) and math.isclose(circle_radius, radius, rel_tol=1e-6)]
        nodes.append(float(built[0]) if built else max(2.0 * math.pi * radius / mean_edge, 6.0))
    gap_edge = 2.0 * math.pi * sum(radii) / sum(nodes)
    annulus = math.pi * (radii[1] ** 2 - radii[0] ** 2)
    elements = max(annulus / (math.sqrt(3.0) / 4.0 * gap_edge ** 2), sum(nodes))   # at least one layer of triangles
    resolved = max(min(nodes) // 2, 1.0)
    return (*nodes, elements, min(number('harmonics', 0) or resolved, resolved))


def _ja_increments(context, time_step) -> float:
    """Mean Jiles-Atherton sub-increments per evaluation: B swinging between -mu0 Ms and mu0 Ms at the fastest sine
    drive (without one: JA_STEPS_PER_PERIOD_GUESS steps per period)."""
    frequencies = [plain_number(feature.params.get('frequency', 50.0), context.parameters) or 0.0
                   for feature in context.physics_spec.features
                   if feature.enabled and feature.type in ('coil', 'magnetic_field', 'solid_conductor')
                   and feature.params.get('waveform', 'sine') == 'sine']
    fastest = max(frequencies, default=0.0)
    steps_per_period = 1.0 / (fastest * time_step) if fastest > 0.0 else JA_STEPS_PER_PERIOD_GUESS
    return max(4.0 / (max(steps_per_period, 2.0) * MAX_SUBSTEP_FRACTION), 1.0)


def jiles_atherton_ops(evaluations, rows, components, increments) -> tuple:
    """Ops of `evaluations` JilesAtherton.evaluate calls on `rows` rows: the sub-increments of its host twin (each value
    its own count: `increments` along one driven component, one on the others) and the numpy passes around it."""
    sub_increments = rows * (increments + components - 1.0)
    return ((evaluations, te.DenseFlops(_JA_FLOPS_PER_INCREMENT * sub_increments, host=True)),
            (evaluations, te.HostStream(_JA_BYTES_PER_VALUE * components * rows)),
            numpy_calls(_JA_NUMPY_CALLS * evaluations))


def _time_estimate(settings_values, mesh, context):
    """Per time step (dt_limit = time_step) the field solves (1, hysteretic x NEWTON_ITERATIONS_GUESS, a dynamic rotor x
    MOTION_ITERATIONS_GUESS) with their operator, band block and Jiles-Atherton work, the 'linear' role (a changed
    operator: GMRES on the old host factor, else refactorised), the energies and fields of the accepted step."""
    unknowns = float(_unknowns(mesh))
    elements = float(mesh.n_elements)
    time_step = float(settings_values['time_step'])
    features = [feature for feature in context.physics_spec.features if feature.enabled]
    hysteretic = context.material_sets('ja_ms')
    bands = _moving_bands(context)
    dynamic = any(band.params.get('motion') == 'dynamic' for band in bands)
    turning = dynamic or any(band.params.get('speed', 0.0) != 0.0 for band in bands)
    changing = hysteretic or turning
    angles = float(MOTION_ITERATIONS_GUESS) if dynamic else 1.0   # rotor angles per step
    iterations = angles * (NEWTON_ITERATIONS_GUESS if hysteretic else 1.0)   # field solves per step
    iterations_kind = 'guess' if hysteretic or dynamic else 'exact'
    circuit_coils = sum(1 for feature in features
                        if feature.type == 'coil' and feature.params.get('drive') == 'circuit')
    counters = ('solvers', context.name, 'counters')
    field_solves = (*counters, 'newton_iterations')
    # built once (a turning band then overwrites its own entries), or per field solve with the hysteretic tangent
    per_operator = (dict(count=iterations, count_kind=iterations_kind, per_step=True, counter=field_solves)
                    if hysteretic else dict(count=1.0))

    entries = lagrange_entries_per_dof(mesh, 1) * unknowns
    fem_elements, band_entries = elements, 0.0
    items = []
    for band in bands:
        inner, outer, annulus_elements, harmonics = _band_counts(band, mesh, context)
        block = (inner + outer) ** 2
        band_entries += block
        fem_elements = max(fem_elements - annulus_elements, 1.0)
        turned_bytes = 0.0 if hysteretic else _TURNED_BYTES_PER_ENTRY * (entries + block)
        block_ops = (te.DenseFlops(4.0 * inner * harmonics * outer, host=True),   # real product over 2 N rows
                     te.HostStream(_BAND_BLOCK_BYTES_PER_ENTRY * block + turned_bytes), numpy_calls(40))
        items += [te.TimeItem('moving-band block', 'angle', angles if turning else 1.0, 'guess' if dynamic else 'exact',
                              block_ops, per_step=turning, counter=(*counters, 'motion_iterations') if dynamic else ()),
                  te.TimeItem('moving-band torque and field', 'step', 1.0, 'exact',
                              (te.HostStream(_BAND_FIELD_BYTES * annulus_elements * harmonics
                                             + _BAND_BLOCK_BYTES_PER_ENTRY * block),   # the accepted angle's matrix
                               te.DenseFlops(16.0 * annulus_elements * harmonics, host=True), numpy_calls(80)),
                              per_step=True)]
    operator_entries = entries + band_entries
    csr_entry_bytes = FLOAT64_BYTES + te.INDEX_BYTES

    # K (+ M / dt): kept without hysteresis, the tangent's at every field solve with it
    stiffness = (*element_term_ops(elements=fem_elements, dofs=unknowns, order=1, degree=2, kind='stiffness',
                                   value_bytes=FLOAT64_BYTES, pml=False, axisymmetric=False),
                 te.HostStream(4.0 * csr_entry_bytes * entries))
    items += [te.TimeItem('P1 stiffness assembly', 'assembly', ops=stiffness, **per_operator),
              te.TimeItem('operator free block', 'operator', **per_operator,
                          ops=(te.HostStream(_OPERATOR_PASSES * csr_entry_bytes * operator_entries),
                               numpy_calls(_OPERATOR_NUMPY_CALLS))),
              te.TimeItem('element B, H and residual', 'solve', iterations, iterations_kind,
                          (te.HostStream(_SOLVE_BYTES_PER_ELEMENT * fem_elements + _SOLVE_BYTES_PER_DOF * unknowns
                                         + 2.0 * csr_entry_bytes * entries),
                           numpy_calls(_SOLVE_NUMPY_CALLS)), per_step=True, counter=field_solves),
              te.TimeItem('energies and element fields', 'step', 1.0, 'exact',
                          (te.HostStream(_STEP_BYTES_PER_ELEMENT * elements + 3.0 * csr_entry_bytes * band_entries),
                           numpy_calls(_STEP_NUMPY_CALLS), te.Transfer(_N_FIELDS * FLOAT32_BYTES * elements)),
                          per_step=True)]
    if hysteretic:
        hysteretic_elements = elements * painted_fraction(mesh, possible_material_names(context.spec, _sets_ja))
        # the accepted step evaluates once more than its field solves
        items.append(te.TimeItem('Jiles-Atherton evaluation', 'solve', iterations, 'guess',
                                 jiles_atherton_ops((iterations + 1.0) / iterations, hysteretic_elements, 2,
                                                    _ja_increments(context, time_step)),
                                 per_step=True, counter=field_solves))

    on_cudss = linear_solver_cudss(context.solvers)
    recycled = changing and not on_cudss
    if recycled:
        resolved = (context.solvers or {}).get('linear')
        choice = 'auto' if resolved is None else resolved.values.get('back_end', 'auto')
        library = 'pardiso' if expected_back_end(choice, 'cpu', n_unknowns=unknowns) == 'pardiso' else 'superlu'
        items.append(te.TimeItem(
            RECYCLED_ITEM, 'iteration', iterations * RECYCLED_GMRES_ITERATIONS_GUESS, 'guess',
            (te.HostSolve(unknowns, 2, True, scale=FEM_FILL_FACTOR, library=library),
             te.HostStream(COMPLEX128_CSR_ENTRY_BYTES * operator_entries + 4 * COMPLEX128_BYTES * unknowns),
             # complex Gram-Schmidt against half the Krylov basis on average
             te.DenseFlops(8.0 * unknowns * 0.5 * RECYCLED_GMRES_ITERATIONS_GUESS, host=True),
             numpy_calls(_GMRES_NUMPY_CALLS)), limit=iterations * RECYCLE_MAX_ITERATIONS, per_step=True,
            counter=('solvers', context.name, 'roles', 'linear', 'counters', 'gmres_iterations')))
    linear = context.solver_work('linear', unknowns=unknowns, nnz=operator_entries, value_bytes=16, dimensions=2,
                                 solves=iterations * (1.0 + circuit_coils) if changing else 1.0,
                                 solves_kind=iterations_kind, per_step=True,
                                 factorizations=(iterations * (REFACTORED_SHARE_GUESS if recycled else 1.0)
                                                 if changing else 1.0),
                                 factorizations_kind='guess' if recycled else iterations_kind,
                                 factorizations_per_step=changing, factor_scale=FEM_FILL_FACTOR,
                                 solve_scale=FEM_FILL_FACTOR, **({} if on_cudss else {'backend': 'cpu'}))
    missing = tuple(label for label, present in (
        ('core-loss windows', any(feature.type == 'core_loss' for feature in features)),
        ('external circuit network solve', circuit_coils > 0)) if present)
    return te.combine((te.TimeEstimate(tuple(items), not_estimated=missing, dt_limit=time_step), linear))


def _steps_in_time(settings_values):
    """Always: backward Euler with dt_limit = time_step (finite), so the type steps a time_dependent study."""
    return True


def _scalar_outputs(settings_values, physics_spec):
    """hysteresis_energy, eddy_energy, eddy_loss, the energy bookkeeping, then <coil>_current / _voltage /
    _flux_linkage per enabled coil, <conductor>_current / _voltage per enabled solid_conductor, <band>_torque / _angle /
    _speed / _mechanical_work (+ _kinetic_energy / _friction_energy / _load_energy of a dynamic rotor) of an enabled
    moving band, <feature>_loss per core_loss."""
    names = ['hysteresis_energy', 'eddy_energy', 'eddy_loss', 'input_energy', 'magnetic_energy',
             'numerical_dissipation', 'energy_balance_error']
    for feature in physics_spec.features:
        if feature.enabled and feature.type == 'coil':
            names.extend(f'{feature.name}_{key}' for key in ('current', 'voltage', 'flux_linkage'))
        elif feature.enabled and feature.type == 'solid_conductor':
            names.extend((f'{feature.name}_current', f'{feature.name}_voltage'))
        elif feature.enabled and feature.type == 'moving_band':
            names.extend(f'{feature.name}_{key}' for key in ('torque', 'angle', 'speed', 'mechanical_work'))
            if feature.params.get('motion') == 'dynamic':
                names.extend(f'{feature.name}_{key}' for key in ('kinetic_energy', 'friction_energy', 'load_energy'))
    return tuple(names + core_loss_scalar_names(physics_spec))


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    return ('Linear Lagrange finite elements on triangles for the out-of-plane vector potential A_z, backward Euler '
            'in time with a Newton loop per step on the hysteretic elements.', [])


# ---- texts ----
_INSULATION_DESCRIPTION = ('A_z = 0 on the selected outer faces: B . n = 0, field lines run along the face (a distant '
                           'boundary). The default of every outer face no other feature sets.')
_PMC_DESCRIPTION = ('n x H = 0 on the selected outer faces (natural condition): field lines cross the face at right '
                    'angles. With no insulation face and no conductor A_z is pinned at one node (B unaffected).')
_FIELD_DESCRIPTION = (
    'Applied tangential magnetic field n x H = n x H0 f(t) on the selected outer window faces (natural condition, '
    'load -int (n x H0)_z f(t) phi ds), f the waveform: H0 = (H_x, H_y) amplitude. A uniform field H_x on the y_lo and '
    'y_hi faces of a slab with PMC sides drives a uniform H_x through it (the B-H loop of a sample). Normal '
    'components do nothing.')
_COIL_DESCRIPTION = (
    'Stranded coil side on the selected domains: J_z = direction turns I(t) / S over the winding (S its area; no eddy '
    'current there), I(t) the waveform (drive current) or set by an external_circuit feature naming the coil (drive '
    "circuit). The return side is a second coil with direction '-z'. Result 'table': [feature, current, voltage, "
    'flux_linkage, resistance] at the latest step (also scalars <feature>_current / _voltage / _flux_linkage): flux '
    'linkage = thickness turns / S int A_z dA, voltage = R_dc I + d(flux linkage)/dt (backward difference), R_dc = '
    'turns^2 thickness / (fill_factor S sigma_dc) (0 where sigma_dc is unset).')
_CONDUCTOR_DESCRIPTION = (
    'Solid conductor on the selected domains (sigma_dc > 0 in every element; not on a coil, another conductor or the '
    'moving band): J_z = sigma_dc (-dA/dt + u) with its own electric potential gradient u, uniform over the '
    'conductor. Drive current: u is an unknown (one bordered row) holding the net current int J_z dA at the waveform '
    '(amplitude 0: an isolated conductor whose eddy currents sum to zero, unlike plain sigma_dc material, whose '
    'conductors are joined at infinity); drive voltage: u = V(t) / thickness. Result \'table\': [feature, current, '
    'voltage, resistance] at the latest step (also scalars <feature>_current / _voltage); voltage = u thickness, '
    'resistance = thickness / int sigma_dc dA (DC). Its ohmic loss is part of q_eddy, eddy_loss and eddy_energy. Not '
    'in an external circuit.')
_PROBE_DESCRIPTION = ('B, H, J_z (element values) or A_z (interpolated) at the point after every step.')
_BH_LOOP_DESCRIPTION = (
    "B-H loop of the element at the point (component 'x' or 'y'): result 'xy' with x = H [A/m] and series B [T], one "
    'point per step (x not monotonic), the step times and loop_energy_density = sum H dB [J/m^3] from the '
    'demagnetised start (over whole cycles of a closed loop: the hysteresis loss per cycle and volume).')
_SCALARS_HELP = (
    'hysteresis_energy [J]: cumulative int H . dB dV over the hysteretic elements (stored plus dissipated; over closed '
    'cycles the hysteresis loss); eddy_energy [J]: cumulative eddy-current loss int int sigma (dA/dt)^2 dV dt; '
    'eddy_loss [W]: at the latest step; per enabled coil <coil>_current, _voltage, _flux_linkage; per solid_conductor '
    '<conductor>_current, _voltage; a moving band\'s '
    '<band>_torque [N m] on the rotor about +z, <band>_angle [deg], <band>_speed [rpm], <band>_mechanical_work [J] '
    '(the '
    'field work on the rotor, sum E_band(A_n, theta_n) - E_band(A_n, theta_n+1) at frozen flux), a dynamic rotor\'s '
    '<band>_kinetic_energy, _friction_energy (b omega^2), _load_energy (T_load omega) [J]. Energy bookkeeping '
    '(cumulative, J): input_energy = sum of I dlambda over the coils (their R I^2 excluded), the applied-field work '
    'and '
    'V I dt of the solid conductors; magnetic_energy = stored energy of the linear elements and the band; '
    'numerical_dissipation = the backward-Euler algorithmic loss (1/2) dH . dB dV + (1/2) dA . K_band dA per step; '
    'energy_balance_error = input_energy - magnetic_energy - mechanical_work - hysteresis_energy - eddy_energy - '
    'numerical_dissipation, 0 up to the solve (Newton) residual: electrical in = stored + mechanical out + losses; '
    + CORE_LOSS_SCALARS_HELP + ' [W] of its latest closed window.')
_BAND_DESCRIPTION = (
    'Rotating machine air gap (no selection): the window elements whose centroids lie between inner_radius and '
    'outer_radius about the centre form an air annulus (mu_dc 1, no sigma_dc, no coil) that leaves the FEM; the field '
    'there solves Laplace exactly in Fourier harmonics (the macro element: harmonics up to half the nodes of the '
    'coarser circle, or the given number) and joins the rotor (inside, meshed in its own frame, turning at speed from '
    'initial_angle) to the stator (outside) at any angle. Draw two circle objects of exactly these radii about the '
    'centre (both circles must be mesh lines) and keep every other element wholly inside or outside the gap. Torque '
    "on the rotor = -dE_band / dtheta (the Maxwell stress in the gap; Arkkio's band average gives the same value). "
    "Result 'xy': x = time, series torque [N m], angle [deg] and speed [rpm] per step (also scalars <feature>_torque, "
    "_angle, _speed, _mechanical_work). Motion 'dynamic': the rotor follows J d omega/dt = T_em - T_load(t, omega, "
    'theta) - b omega, d theta/dt = omega from initial_angle and speed, backward Euler coupled inside each step by a '
    'secant iteration on the angle (each iterate a field solve at that angle, so the accepted field, torque and angle '
    'agree to angle_tolerance; stiff electrical time constants stay implicit). The fixed point alone would need dt < '
    'sqrt(J / k) for a magnetic stiffness k; the secant does not, but resolve the mechanical period anyway (backward '
    'Euler damps it and lengthens it by (omega_n dt)^2 / 3). One moving band per physics: several bands (several '
    'rotors) are refused. Rotor-side fields, probes, B-H loops and coils are in the rotor frame (the displayed rotor '
    'does not turn); the band elements show the analytic field in the stator frame. Eddy currents in the rotor are '
    'correct in its own frame (no motional term).')
_PHYSICS_DESCRIPTION = (
    'Planar 2D time-domain magnetics by the out-of-plane vector potential: curl(H(B)) + sigma_dc dA_z/dt = J_coil, B = '
    'curl(A_z z). H(B) is linear (mu_dc per axis) or, where a material sets ja_ms > 0, the inverse Jiles-Atherton '
    'hysteresis model (ja_ms, ja_a, ja_k, ja_c, ja_alpha; applied per in-plane component: exact for fields along one '
    'axis, an approximation for rotating fields). Permanent magnets: remanence_x / _y in linear elements, H = (B - '
    'B_r) / (mu0 mu_dc) (not beside ja_ms). P1 Lagrange elements on the window (B constant per element), '
    'backward Euler with time_step, a Newton loop per step on the tangent dH/dB (one symmetric factor per iteration; '
    'a linear model factorises once). Eddy currents J = -sigma_dc dA/dt (conductors joined at infinity: no electric '
    'scalar potential, so a conductor carries a net current), except in solid_conductor features: J = sigma_dc '
    '(-dA/dt + u) with u per conductor from its net current (0: isolated) or voltage. Stranded coils with current '
    'waveforms or an external '
    'circuit (R / L / C / V / I netlist, backward Euler, committed per accepted step). Rotating machines: one moving '
    'band (an analytic air-gap annulus) turns the rotor at a prescribed speed or by its equation of motion (inertia, '
    'damping, load torque) and gives torque, angle and speed. Energy bookkeeping scalars check electrical input = '
    'stored + mechanical output + losses per step. Iron loss: feature core_loss (Steinmetz / iGSE / Bertotti over '
    'windows of the element B(t), field q_core). Outer faces '
    'default to magnetic insulation. Planar only (no axisymmetric geometry); mirror planes are refused.')
_PHYSICS_SUMMARY = ('Time-domain magnetic fields in 2D with eddy currents, magnetic hysteresis (Jiles-Atherton), '
                    'permanent magnets and rotating machines: B-H loops, hysteresis and eddy losses, torque, coils '
                    'driven by waveforms or circuits.')


# ---- type ----
_FEATURES = (
    FeatureType('magnetic_insulation', 'Magnetic insulation', 'boundary_condition', 'boundary', allow_interior=False,
                summary='Makes the magnetic field run along the selected domain faces, as on a far boundary. Every '
                        'face without another condition has it.',
                description=_INSULATION_DESCRIPTION, apply=_apply_insulation, grids=_GRIDS),
    FeatureType('perfect_magnetic_conductor', 'Perfect magnetic conductor', 'boundary_condition', 'boundary',
                allow_interior=False,
                summary='Makes the magnetic field cross the selected domain faces at right angles.',
                description=_PMC_DESCRIPTION, apply=_apply_natural, grids=_GRIDS),
    FeatureType('magnetic_field', 'Applied magnetic field', 'boundary_condition', 'boundary', allow_interior=False,
                params=(Param('H_x', 'float', 0.0, label='Applied magnetic field x', unit='A/m',
                              help='Amplitude (tangential part used).', tip='Applied field along x.'),
                        Param('H_y', 'float', 0.0, label='Applied magnetic field y', unit='A/m',
                              help='Amplitude (tangential part used).', tip='Applied field along y.'),
                        *_waveform_params()),
                summary='Applies a time-varying magnetic field along the selected outer faces.',
                description=_FIELD_DESCRIPTION, apply=_apply_field, grids=_GRIDS),
    FeatureType('coil', 'Coil', 'domain_condition', 'domain', result_kind='table',
                params=(Param('drive', 'choice', 'current', label='Drive', choices=('current', 'circuit'),
                              choice_labels=(('current', 'Current waveform'), ('circuit', 'External circuit')),
                              help="'current': the waveform below; 'circuit': an external_circuit feature naming this "
                                   'coil sets the current.',
                              tip='Whether the current is given or set by an external circuit.'),
                        Param('current', 'float', 1.0, label='Current amplitude', unit='A',
                              visible_if=(('drive', ('current',)),), help='Per turn.',
                              tip='Amplitude of the current in each turn.'),
                        *_waveform_params((('drive', ('current',)),)),
                        Param('direction', 'choice', '+z', label='Direction', choices=('+z', '-z'),
                              help='Sense of positive current (out of the plane: +z).',
                              tip='Whether positive current flows out of or into the plane.'),
                        Param('turns', 'int', 1, label='Turns', unit='1', min=1, help='Spread over the winding.',
                              tip='Number of wire turns in the winding.'),
                        Param('fill_factor', 'float', 1.0, label='Copper fill factor', unit='1', min=0.0, max=1.0,
                              min_exclusive=True, help='Conducting share of the winding (R_dc).',
                              tip='Share of the winding cross-section that is wire; sets the coil resistance.')),
                summary='A winding of many thin turns; reports its current, voltage and flux linkage at every step.',
                description=_COIL_DESCRIPTION, apply=_apply_coil, result=_coil_result, validate=validate_circuit_drive,
                grids=_GRIDS),
    FeatureType('solid_conductor', 'Solid conductor', 'domain_condition', 'domain', result_kind='table',
                params=(Param('drive', 'choice', 'current', label='Drive', choices=('current', 'voltage'),
                              choice_labels=(('current', 'Net current'), ('voltage', 'Voltage')),
                              help="'current': the net current through the conductor follows the waveform (amplitude "
                                   "0: an isolated conductor, eddy currents only); 'voltage': the waveform across the "
                                   'thickness.',
                              tip='Whether the net current or the voltage of the conductor is given.'),
                        Param('current', 'float', 0.0, label='Current amplitude', unit='A',
                              visible_if=(('drive', ('current',)),), help='Net current along +z.',
                              tip='Net current through the conductor; 0 for an isolated piece of metal.'),
                        Param('voltage', 'float', 1.0, label='Voltage amplitude', unit='V',
                              visible_if=(('drive', ('voltage',)),),
                              help='Across the out-of-plane thickness, + drives current along +z.',
                              tip='Voltage applied along the conductor (out of the plane).'),
                        *_waveform_params()),
                summary='A massive conductor with eddy currents and a net current or voltage of its own; reports '
                        'its current, voltage and resistance at every step.',
                description=_CONDUCTOR_DESCRIPTION, apply=_apply_solid_conductor, result=_conductor_result,
                grids=_GRIDS),
    FeatureType('probe', 'Magnetic probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                params=(Param('component', 'choice', 'B_abs', label='Quantity',
                              choices=('B_abs', 'B_x', 'B_y', 'H_x', 'H_y', 'J_z', 'A_z'),
                              choice_labels=tuple((name, MAGNETIC_TRANSIENT_FIELD_INFOS[name].label)
                                                  for name in ('B_abs', 'B_x', 'B_y', 'H_x', 'H_y', 'J_z', 'A_z')),
                              help='Sampled after every step.', tip='Quantity recorded at the point.'),),
                result_kind='timeseries',
                summary='Records a magnetic quantity at a point after every time step.',
                description=_PROBE_DESCRIPTION, apply=_apply_probe, result=_probe_result,
                validate=validate_points_inside, grids=_GRIDS),
    FeatureType('bh_loop', 'B-H loop', 'probe', 'point', object_kinds=('point',), max_entities=1,
                params=(Param('axis', 'choice', 'x', label='Component', choices=('x', 'y'),
                              help='Component of B and H recorded.', tip='Which component of B and H to record.'),),
                result_kind='xy',
                summary='Records the B-H loop at a point and the energy it encloses.',
                description=_BH_LOOP_DESCRIPTION, apply=_apply_bh_loop, result=_bh_loop_result,
                validate=validate_points_inside, grids=_GRIDS),
    FeatureType('moving_band', 'Moving band (rotating machine)', 'domain_condition', None, result_kind='xy',
                params=(Param('centre_x', 'float', 0.0, label='Centre x', unit='m', help='Rotation axis x.',
                              tip='x of the rotation axis.'),
                        Param('centre_y', 'float', 0.0, label='Centre y', unit='m', help='Rotation axis y.',
                              tip='y of the rotation axis.'),
                        Param('inner_radius', 'float', 1e-2, label='Rotor radius', unit='m', min=0.0,
                              min_exclusive=True, help='Inner circle of the air-gap band (the rotor outline).',
                              tip='Radius of the rotor surface; a circle object of this radius must exist.'),
                        Param('outer_radius', 'float', 1.1e-2, label='Stator bore radius', unit='m', min=0.0,
                              min_exclusive=True, help='Outer circle of the air-gap band (the stator bore).',
                              tip='Radius of the stator bore; a circle object of this radius must exist.'),
                        Param('motion', 'choice', 'prescribed', label='Motion', choices=('prescribed', 'dynamic'),
                              choice_labels=(('prescribed', 'Prescribed speed'),
                                             ('dynamic', 'Equation of motion (inertia, load)')),
                              help="'prescribed': theta = initial_angle + speed t; 'dynamic': J d omega/dt = T_em - "
                                   'T_load - b omega from initial_angle and speed, solved with the field each step.',
                              tip='Whether the rotor turns at a set speed or is driven by the magnetic torque '
                                  'against its inertia and load.'),
                        Param('speed', 'float', 0.0, label='Speed', unit='rpm',
                              help='Prescribed rotor speed (dynamic: the initial speed), counter-clockwise > 0.',
                              tip='Rotation speed of the rotor in revolutions per minute (its starting speed when '
                                  'it moves by its equation of motion).'),
                        Param('inertia', 'float', 1e-4, label='Rotor inertia', unit='kg m^2', min=0.0,
                              min_exclusive=True, visible_if=_DYNAMIC,
                              help='Moment of inertia J of the rotor and load about the axis, for the model '
                                   'thickness (a solid cylinder: m R^2 / 2).',
                              tip='Moment of inertia of everything that turns with the rotor.'),
                        Param('damping', 'float', 0.0, label='Viscous damping', unit='N m s', min=0.0,
                              visible_if=_DYNAMIC, help='b of the friction torque b omega (per radian per second).',
                              tip='Friction torque per unit speed; 0 for none.'),
                        Param('load_torque', 'str', '0', label='Load torque', unit='N m', visible_if=_DYNAMIC,
                              help='Expression of the parameters, t [s], omega [rad/s] and theta [rad]; > 0 opposes '
                                   'counter-clockwise rotation (a brake or driven load), e.g. 0.5 + 1e-3 * omega '
                                   '(fan: c * omega * abs(omega)); for the model thickness.',
                              tip='Torque the load takes from the shaft; may depend on time t and speed omega.'),
                        Param('angle_tolerance', 'float', 1e-10, label='Angle tolerance', unit='rad', min=0.0,
                              min_exclusive=True, visible_if=_DYNAMIC,
                              help='Angle residual ending the per-step angle loop (each iteration one field solve).',
                              tip='Accuracy of the rotor angle in each step; keep the default.'),
                        Param('motion_max_iterations', 'int', 20, label='Angle iteration limit', unit='1', min=1,
                              visible_if=_DYNAMIC,
                              help='A step whose angle loop has not converged by then stops the run (error).',
                              tip='Most field solves per step for the rotor angle before the run stops.'),
                        Param('initial_angle', 'float', 0.0, label='Initial angle', unit='deg',
                              help='Rotor angle at t = 0 relative to the meshed position.',
                              tip='Starting angle of the rotor.'),
                        Param('harmonics', 'int', 0, label='Harmonics', unit='1', min=0,
                              help='Fourier harmonics of the gap field; 0 = half the nodes of the coarser circle '
                                   '(the most the P1 traces resolve).',
                              tip='Number of air-gap harmonics; 0 picks the most the mesh resolves.')),
                summary='Turns a rotor inside an air gap at a set speed, or lets the magnetic torque drive it '
                        'against its inertia and load, and reports torque, angle and speed.',
                description=_BAND_DESCRIPTION, apply=_apply_moving_band, result=_band_result,
                validate=_validate_band, grids=_GRIDS),
    external_circuit_feature(('coil',), _GRIDS),
    core_loss_feature(_GRIDS, True, 'W', 'mean over the latest closed window of each region, in W for the model '
                                         'thickness'),
)

_FIELD_INFOS = tuple(MAGNETIC_TRANSIENT_FIELD_INFOS.values())

MAGNETIC_FIELDS_TRANSIENT = PhysicsType(
    name=MAGNETIC_TRANSIENT_TYPE_NAME,
    label='Magnetic Fields, Transient',
    default_instance_name='magnetic',
    family='',
    group='electrical',
    dimensions=(2,),
    description=_PHYSICS_DESCRIPTION,
    summary=_PHYSICS_SUMMARY,
    settings=_SETTINGS,
    features=_FEATURES,
    material_properties=_MATERIAL_PROPERTIES,
    material_schema=dict(MAGNETIC_TRANSIENT_SCHEMA),
    optional_material_schema=dict(OPTIONAL_MAGNETIC_TRANSIENT_SCHEMA),
    state_fields=tuple(info for info in _FIELD_INFOS if info.name != 'A_z'),
    output_fields=_FIELD_INFOS,
    supported_studies=(TIME_DEPENDENT_STUDY,),
    default_study={'type': TIME_DEPENDENT_STUDY, 'settings': {'duration': 0.04}},
    uses_dispersion=False,
    create=_create,
    steps_in_time=_steps_in_time,
    validate=_validate_transient,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    scalar_outputs=_scalar_outputs,
    scalar_outputs_help=_SCALARS_HELP,
    solver_roles={'linear': MAGNETIC_TRANSIENT_LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # host-assembled system; the float32 element state on the Domain's xp
    grids=_GRIDS,
    mesh_method=_mesh_method,
)


def _selftest_cases():
    """The magnetic_fields_transient SelfTestCases (imported on the first registry.selftests())."""
    from .selftests_transient import TRANSIENT_SELFTEST_CASES
    from .selftests_transient_motion import TRANSIENT_MOTION_SELFTEST_CASES
    return TRANSIENT_SELFTEST_CASES + TRANSIENT_MOTION_SELFTEST_CASES


def register(registry):
    """The magnetic_fields_transient type, then its selftest loader."""
    registry.register_physics(MAGNETIC_FIELDS_TRANSIENT)
    registry.register_selftests(_selftest_cases)
