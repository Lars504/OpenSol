"""Model-layer definition of the 'magnetic_fields_h_transient' physics type (2D planar H formulation of time-domain
magnetics on triangles: E-J power-law superconductors, normal conductors, transport currents per conductor, an applied
uniform field; settings, materials, features, validation, estimates, scalars) and its selftest loader; registered
through definition.py. The create builds MagneticHTransientFEMPhysics (h_formulation.py). Imports no cupy at module
level."""
import math

from ...core import time_estimate as te
from ...core.constants import MU0, TRIANGLE_MESH
from ...core.memory_estimate import (COMPLEX128_CSR_ENTRY_BYTES, FLOAT32_BYTES, FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES,
                                     INT64_BYTES, MemoryEstimate, host_lu_bytes)
from ...core.mirror import mirror_faces
from ...fem.diffusion import FEM_FILL_FACTOR
from ...model.definition_helpers import (MAGNETIC_AC_DIRECT_BACK_ENDS, enabled_feature_entities, face_conflicts,
                                         linear_solver_cudss, numpy_calls, plain_number, validate_points_inside)
from ...model.schema import TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, PhysicsType, feature_path
from ...solvers.direct_estimates import SPLU_LIMIT_UNKNOWNS, SPLU_WARN_UNKNOWNS
from ...solvers.roles import SolverRole
from ...solvers.sparse_direct import scipy_available
from ..circuit_feature import ADAPTIVE_TIME_STEP_SETTING, DEFAULT_TIME_TOLERANCE, TIME_TOLERANCE_SETTING
from ..harmonic_direct import cudss_ldlt_estimate_items, host_ldlt_factor_items
from .definition_ac import MAGNETIC_AC_MATERIAL_PROPERTIES
from .definition_magnetostatics import MAGNETOSTATICS_MATERIAL_PROPERTIES, validate_whole_window
from .definition_magnets import superconductor_feature
from .definition_waveforms import waveform_from_values, waveform_issues, waveform_params
from .materials import MAGNETIC_AC_SCHEMA
from .renderer import MAGNETIC_H_FIELD_INFOS
from .superconductor import SUPERCONDUCTOR_FEATURE

MAGNETIC_H_TYPE_NAME = 'magnetic_fields_h_transient'   # = h_formulation.MagneticHTransientFEMPhysics.type_label
_GRIDS = (TRIANGLE_MESH,)
_OUTER_FACES = ('x_lo', 'x_hi', 'y_lo', 'y_hi')
_FACE_FEATURES = frozenset({'magnetic_insulation', 'perfect_magnetic_conductor'})
_TIME_SCHEMES = ('backward_euler', 'bdf2')           # = h_formulation.H_TIME_SCHEMES (that module imports cupy)
_AIR_RESISTIVITY = 1.0                               # Ohm m, = h_formulation.DEFAULT_AIR_RESISTIVITY
_CONDITIONING_LIMIT = 1e12   # rho_air dt / (mu0 min |K|): curl over mass scale of the tangent above which we warn
_REGION_KEYS = ('loss', 'energy', 'cycle_loss', 'magnetization_x', 'magnetization_y')
# The 'linear' job: one real symmetric (SPD) factor per Newton tangent (circuit.RecycledFactor real=True; a linear
# model keeps it while c0 / dt holds); Automatic on the gpu backend with nvmath-python a double cuDSS factor.
MAGNETIC_H_LINEAR_ROLE = SolverRole('general', 'sparse_direct', precisions=('double',),
                                    setting_choices={'back_end': MAGNETIC_AC_DIRECT_BACK_ENDS},
                                    auto_back_ends={TRIANGLE_MESH: 'cudss'})
NEWTON_ITERATIONS_GUESS = 6      # Newton iterations per step with superconductors (uncalibrated)
LINE_SEARCH_EVALUATIONS_GUESS = 4   # law evaluations per line search (uncalibrated)


# ---- settings ----
_SETTINGS = (
    Param('time_step', 'float', 1e-3, label='Time step', unit='s', min=0.0, min_exclusive=True,
          help='Largest step (dt_limit): every step is time_step (landing on the study times; a Newton failure '
               'retakes it at a quarter and grows back by 2 per step), with adaptive_time_step the local-error '
               'controller may shorten it. Keep 100 or more steps per period of the drive for AC losses.',
          tip='Length of one time step; use at least 100 steps per period of the drive.'),
    Param('time_scheme', 'choice', 'backward_euler', label='Time scheme', choices=_TIME_SCHEMES,
          choice_labels=(('backward_euler', 'Backward Euler (first order)'),
                         ('bdf2', 'Second-order backward differences')),
          help="'backward_euler': first order, strongly damped; 'bdf2': variable-step BDF2 (backward Euler after a "
               'start or restart). numerical_dissipation holds the algorithmic energy of either.',
          tip='How the time steps are taken. Backward Euler is robust; the second-order scheme is more accurate.'),
    Param(ADAPTIVE_TIME_STEP_SETTING, 'bool', False, label='Adaptive time step',
          help='True: the step length follows the local truncation error of the edge circulations h against '
               'time_tolerance (core.time_stepping.StepController, steps up to time_step, rejected steps retaken '
               'shorter; the first step from rest is accepted unjudged and restarts). False: time_step throughout.',
          tip='Let the step length follow the accuracy of the solution.'),
    Param(TIME_TOLERANCE_SETTING, 'float', DEFAULT_TIME_TOLERANCE, label='Time tolerance', unit='1', min=0.0,
          min_exclusive=True, max=0.1, visible_if=((ADAPTIVE_TIME_STEP_SETTING, (True,)),),
          help='Relative local error per step of the adaptive steps (absolute part: this x the peak |h|).',
          tip='Accuracy of each adaptive step.'),
    Param('thickness', 'float', 1.0, label='Thickness', unit='m', min=0.0, min_exclusive=True,
          help='Out-of-plane length: losses, energies and transport voltages are for this length (1 m: per metre).',
          tip='Depth of the device out of the drawing plane.'),
    Param('air_resistivity', 'float', _AIR_RESISTIVITY, label='Air resistivity', unit='Ohm m', min=0.0,
          min_exclusive=True,
          help='Resistivity of every element that is neither superconducting nor of sigma_dc > 0 (air, iron, '
               'insulators): the H formulation needs a finite rho there. 1 Ohm m (default) keeps its eddy time mu0 L^2 '
               '/ rho_air far below any step; much larger values only worsen the tangent conditioning (warning when '
               'rho_air dt / (mu0 smallest element area) > 1e12). Currents in it are not physical: check q_loss there.',
          tip='Resistivity given to the air and other non-conducting regions; keep the default.'),
    Param('nonlinear_tolerance', 'float', 1e-6, label='Newton tolerance', unit='1', min=0.0, min_exclusive=True,
          max=1e-2,
          help='Largest edge change of a full Newton step relative to max |h| that ends a step (a linear model solves '
               'each step once). Each iteration takes the exact minimum of the convex step functional along the '
               'Newton direction (line search).',
          tip='Accuracy of each nonlinear step; keep the default.'),
    Param('nonlinear_max_iterations', 'int', 50, label='Newton iteration limit', unit='1', min=1,
          help='A step that has not converged by then is retaken at a quarter of its length (the run stops only when '
               'the step falls below 1e-9 time_step).',
          tip='Most Newton iterations per step before the step is retaken shorter.'),
)


def _named(params, name):
    return next(param for param in params if param.name == name)


_MATERIAL_PROPERTIES = (
    *MAGNETOSTATICS_MATERIAL_PROPERTIES[:3],   # mu_dc, mu_dc_xx, mu_dc_yy (shared Param objects)
    *(param for param in MAGNETIC_AC_MATERIAL_PROPERTIES if param.name in ('sigma_dc', 'sigma_dc_xx', 'sigma_dc_yy')),
)


# ---- feature callbacks ----
def _apply_insulation(ctx, solver, feature_spec, values, selection):
    solver.set_insulation(ctx.boundary_edges(selection.entities))
    return None


def _apply_pmc(ctx, solver, feature_spec, values, selection):
    solver.set_perfect_magnetic_conductor(ctx.boundary_edges(selection.entities))
    return None


def _apply_external_field(ctx, solver, feature_spec, values, selection):
    return solver.add_external_field(feature_spec.name, values['B_x'], values['B_y'],
                                     waveform_from_values(values, ctx.parameters))


def _apply_conductor(ctx, solver, feature_spec, values, selection):
    return solver.add_conductor(feature_spec.name, ctx.domain_mask(selection.entities), values['current'],
                                waveform_from_values(values, ctx.parameters))


_CONDUCTOR_COLUMNS = ('current', 'voltage', 'loss', 'cycle_loss')
_CONDUCTOR_UNITS = ('A', 'V', 'W', 'J')


def _conductor_result(session, solver, conductor, feature_spec, options):
    """One table row [feature, current, voltage, loss, cycle_loss] at the latest step (for the thickness)."""
    scalars = solver.scalars()
    row = tuple(scalars.get(f'{conductor.name}_{key}', 0.0) for key in _CONDUCTOR_COLUMNS)
    return {'kind': 'table', 'columns': ['feature', *_CONDUCTOR_COLUMNS], 'units': ['', *_CONDUCTOR_UNITS],
            'rows': [[conductor.name, *row]], 'time': solver.time, **dict(zip(_CONDUCTOR_COLUMNS, row))}


def _apply_probe(ctx, solver, feature_spec, values, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"'{feature_spec.name}' needs exactly one point object, got {len(selection.objects)}")
    return solver.add_probe_at(ctx.point(selection.objects[0]), values['component'], name=feature_spec.name)


def _probe_result(session, solver, probe, feature_spec, options):
    from ...core.monitors import probe_result   # lazy: core.monitors imports cupy
    return probe_result(probe, unit=MAGNETIC_H_FIELD_INFOS[probe.field_component].unit)


def _validate_waveform(vctx, physics_spec, feature_spec, values):
    return waveform_issues(vctx, physics_spec, feature_spec, values)


def _validate_external_field(vctx, physics_spec, feature_spec, values):
    return (validate_whole_window(vctx, physics_spec, feature_spec, values)
            + waveform_issues(vctx, physics_spec, feature_spec, values))


def _driven(vctx, physics_spec) -> list:
    """Names of the enabled conductors whose current amplitude may be nonzero."""
    return [feature.name for feature in physics_spec.features
            if feature.enabled and feature.type == 'conductor'
            and plain_number(feature.params.get('current', 0.0), vctx.parameters) != 0.0]


def _validate_h(vctx, physics_spec, settings_values):
    """Face conflicts; model mirror planes (refused); at most one external field; a transport current beside a face
    feature (error: every outer face must hold the applied field); scipy; a cusolver_qr node; the host direct size
    limits; the air-resistivity conditioning (warning)."""
    path = ('physics', physics_spec.name)
    enabled = [feature for feature in physics_spec.features if feature.enabled]
    issues = face_conflicts(vctx, physics_spec, _FACE_FEATURES, path)
    mirrors = mirror_faces(vctx.spec, physics_spec.name)
    if mirrors:
        issues.append(Issue('error', path, f"{MAGNETIC_H_TYPE_NAME} has no mirror planes (model mirror faces "
                                           f"{', '.join(sorted(mirrors))}): model the whole cross-section"))
    externals = [feature.name for feature in enabled if feature.type == 'external_field']
    if len(externals) > 1:
        issues.append(Issue('error', path, f"{len(externals)} external_field features ({', '.join(externals)}): at "
                                           'most one per physics'))
    driven = _driven(vctx, physics_spec)
    if driven:
        for feature, entities in enabled_feature_entities(vctx, physics_spec, _FACE_FEATURES):
            faces = [face for face in _OUTER_FACES if face in entities]
            if faces:
                issues.append(Issue('error', feature_path(physics_spec, feature),
                                    f"conductor '{driven[0]}' carries a transport current: every outer face must hold "
                                    f"the applied field, but this {feature.type} sets {', '.join(faces)} (remove it; "
                                    'keep the outer faces well away from the conductors)'))
    if not scipy_available():
        issues.append(Issue('error', path, f'{MAGNETIC_H_TYPE_NAME} assembles on the host with scipy: pip install '
                                           'scipy'))
        return issues
    resolved = (vctx.solvers(physics_spec) or {}).get('linear')
    if resolved is not None and resolved.values.get('back_end') == 'cusolver_qr':
        issues.append(Issue('error', path, f"linear solver '{resolved.node}': {MAGNETIC_H_TYPE_NAME} factorises host "
                                           'matrices: use a host direct or cuDSS back end, or Automatic'))
    mesh = vctx.mesh
    if mesh is not None and mesh.kind == TRIANGLE_MESH:
        unknowns = _unknowns(mesh)
        if not linear_solver_cudss(vctx.solvers(physics_spec)):
            if unknowns > SPLU_LIMIT_UNKNOWNS:
                issues.append(Issue('error', path, f'{unknowns:,} unknowns exceed the {SPLU_LIMIT_UNKNOWNS:,} limit of '
                                                   'the host direct solver: coarsen the mesh or run on the gpu with '
                                                   'cuDSS'))
            elif unknowns > SPLU_WARN_UNKNOWNS:
                issues.append(Issue('warning', path, f'{unknowns:,} unknowns: every Newton iteration refactorises a '
                                                     'host factor of many GB'))
        rho = (settings_values or {}).get('air_resistivity', _AIR_RESISTIVITY)
        step = (settings_values or {}).get('time_step')
        if isinstance(rho, (int, float)) and isinstance(step, (int, float)) and mesh.dx_min > 0.0:
            ratio = rho * step / (MU0 * math.sqrt(3.0) / 4.0 * mesh.dx_min ** 2)
            if ratio > _CONDITIONING_LIMIT:
                issues.append(Issue('warning', path, f'air_resistivity x time_step / (mu0 smallest element area) = '
                                                     f'{ratio:.2g} > {_CONDITIONING_LIMIT:g}: the tangent is badly '
                                                     'conditioned (Newton may stall); lower air_resistivity'))
    return issues


# ---- physics factory, estimates ----
def _create(ctx, physics_spec, values):
    """MagneticHTransientFEMPhysics with the build's 'linear' runtime; model mirror faces raise."""
    mirrors = mirror_faces(ctx.spec, physics_spec.name)
    if mirrors:
        raise ValueError(f"{MAGNETIC_H_TYPE_NAME} '{physics_spec.name}' has no mirror planes (model mirror faces "
                         f"{', '.join(sorted(mirrors))})")
    from .h_formulation import MagneticHTransientFEMPhysics   # lazy: the solver imports cupy
    return MagneticHTransientFEMPhysics(ctx.domain, values['time_step'], thickness=values['thickness'],
                                        air_resistivity=values['air_resistivity'],
                                        nonlinear_tolerance=values['nonlinear_tolerance'],
                                        nonlinear_max_iterations=values['nonlinear_max_iterations'],
                                        host_solver=ctx.solvers(physics_spec.name)['linear'],
                                        time_scheme=values['time_scheme'],
                                        adaptive_time_step=values[ADAPTIVE_TIME_STEP_SETTING],
                                        time_tolerance=values[TIME_TOLERANCE_SETTING])


def _unknowns(mesh) -> int:
    """Whitney edge dofs of a TriangleMeshEstimate (edges; held edges not taken out)."""
    return int(mesh.n_edges)


def _entries(mesh) -> int:
    """Stored entries of the edge operator: each edge + 2 x the 3 edge pairs of every triangle."""
    return int(mesh.n_edges) + 6 * int(mesh.n_elements)


def _enabled(context, feature_type) -> list:
    return [feature for feature in context.physics_spec.features if feature.enabled and feature.type == feature_type]


_N_FIELDS = 9            # h_formulation.H_FIELD_NAMES
_CSR_COPIES = 4          # host CSR copies: mass, the tangent, its blocks_csr summation and tocsr copy
# float64 values per window element kept: Whitney masses x / y, the mu mass blocks, s s^T / |K|, the held mask (5 x 9),
# curl weights, signs, mean operator (3 + 3 + 6), area, centroid, mu, rho, mean B, J (1 + 2 + 2 + 1 + 2 + 1), the
# tangent blocks and their product temporaries (2 x 9), the law's E, dE/dJ and the line-search trial (6)
_ELEMENT_VALUES = 92
_DOF_VECTORS = 14        # float64 per dof: h, history (4 kept), held / free masks, update, residuals, products
_ELEMENT_RESULTS = _N_FIELDS + 3   # host float64 per mesh element: the fields and the material reads


def _memory_estimate(settings_values, mesh, context):
    """Host: the real SPD factor (SuperLU heuristic x FEM_FILL_FACTOR in float64; MUMPS / PARDISO scaled; cuDSS:
    cudss_ldlt_estimate_items), the CSR copies, the element and dof arrays, the conductor columns and their K^-1 C
    responses, the element results; device: the float32 element fields."""
    dofs = _unknowns(mesh)
    elements = int(mesh.n_elements)
    entries = _entries(mesh)
    superlu = FEM_FILL_FACTOR * host_lu_bytes(dofs) * FLOAT64_CSR_ENTRY_BYTES / COMPLEX128_CSR_ENTRY_BYTES
    factor_items = host_ldlt_factor_items(context, 'SuperLU L + U factors (float64, FEM heuristic, uncalibrated)',
                                          superlu, dofs, entries, value_bytes=FLOAT64_BYTES)
    conductors = len(_enabled(context, 'conductor'))
    built_items = (('host matrices (CSR copies, float64)', _CSR_COPIES * FLOAT64_CSR_ENTRY_BYTES * entries),
                   ('element geometry, Whitney blocks and law arrays (host float64)',
                    _ELEMENT_VALUES * FLOAT64_BYTES * elements + 3 * INT64_BYTES * elements),
                   ('edge vectors and history (host float64)', _DOF_VECTORS * FLOAT64_BYTES * dofs),
                   ('conductor constraints and responses K^-1 C (host float64)',
                    2 * conductors * FLOAT64_BYTES * dofs),
                   ('element results and materials (host float64)', _ELEMENT_RESULTS * FLOAT64_BYTES * elements))
    cudss = cudss_ldlt_estimate_items(context, dofs, entries, tuple(param.name for param in _MATERIAL_PROPERTIES),
                                      value_bytes=FLOAT64_BYTES)
    fields = ((f'element fields ({_N_FIELDS} x float32)', _N_FIELDS * FLOAT32_BYTES * elements),)
    return MemoryEstimate.from_items(fields, host_items=factor_items + built_items, **cudss)


# Host work per Newton iteration, counted from the code (bytes read + written by the numpy passes, numpy calls)
_TANGENT_BYTES_PER_ELEMENT = 9 * 8 * 6     # blocks: scale x mass + slope x curl, the mask, blocks_csr summation
_RESIDUAL_BYTES_PER_ELEMENT = 200          # J gather, the law, the E s scatter
_RESIDUAL_BYTES_PER_DOF = 64               # mass product, sums, masks
_LAW_BYTES_PER_ELEMENT = 120               # one line-search evaluation: trial J, the power law, two dot products
_ACCEPT_BYTES_PER_ELEMENT = 600            # _accept / _set_fields: energies, densities, mean H and B, the fields
_ITERATION_NUMPY_CALLS = 60
_ACCEPT_NUMPY_CALLS = 80


def _time_estimate(settings_values, mesh, context):
    """Per time step (dt_limit = time_step): with superconductors NEWTON_ITERATIONS_GUESS Newton iterations, each a
    tangent assembly, two residuals, one factorisation and 1 + conductors solves, a line search of
    LINE_SEARCH_EVALUATIONS_GUESS law evaluations; a linear model one solve per step on a factor kept while c0 / dt holds
    (factorised once, twice with bdf2); the accepted step's energies and fields. Adaptive steps, rejections and
    Newton retakes are not counted (not_estimated)."""
    unknowns = float(_unknowns(mesh))
    elements = float(mesh.n_elements)
    entries = float(_entries(mesh))
    time_step = float(settings_values['time_step'])
    bdf2 = settings_values.get('time_scheme') == 'bdf2'
    nonlinear = bool(_enabled(context, SUPERCONDUCTOR_FEATURE))
    conductors = float(len(_enabled(context, 'conductor')))
    iterations = float(NEWTON_ITERATIONS_GUESS) if nonlinear else 1.0
    kind = 'guess' if nonlinear else 'exact'
    counter = ('solvers', context.name, 'counters', 'newton_iterations')
    csr_entry_bytes = FLOAT64_BYTES + te.INDEX_BYTES
    items = [
        te.TimeItem('tangent assembly', 'iteration', iterations if nonlinear else (2.0 if bdf2 else 1.0),
                    kind, (te.HostStream(_TANGENT_BYTES_PER_ELEMENT * elements + 3.0 * csr_entry_bytes * entries),
                           numpy_calls(20)), per_step=nonlinear, counter=counter if nonlinear else ()),
        te.TimeItem('residual and update', 'iteration', iterations, kind,
                    (te.HostStream(2.0 * (_RESIDUAL_BYTES_PER_ELEMENT * elements + _RESIDUAL_BYTES_PER_DOF * unknowns
                                          + csr_entry_bytes * entries)),
                     numpy_calls(_ITERATION_NUMPY_CALLS)), per_step=True, counter=counter if nonlinear else ()),
        te.TimeItem('accepted step: energies and fields', 'step', 1.0, 'exact',
                    (te.HostStream(_ACCEPT_BYTES_PER_ELEMENT * elements + 3.0 * csr_entry_bytes * entries),
                     numpy_calls(_ACCEPT_NUMPY_CALLS), te.Transfer(_N_FIELDS * FLOAT32_BYTES * elements)),
                    per_step=True)]
    if nonlinear:
        items.append(te.TimeItem('line search (law evaluations)', 'iteration',
                                 iterations * LINE_SEARCH_EVALUATIONS_GUESS, 'guess',
                                 (te.HostStream(_LAW_BYTES_PER_ELEMENT * elements), numpy_calls(12)), per_step=True,
                                 counter=('solvers', context.name, 'counters', 'line_search_evaluations')))
    on_cudss = linear_solver_cudss(context.solvers)
    linear = context.solver_work('linear', unknowns=unknowns, nnz=entries, value_bytes=8, dimensions=2,
                                 solves=iterations * (1.0 + conductors), solves_kind=kind, per_step=True,
                                 factorizations=iterations if nonlinear else (2.0 if bdf2 else 1.0),
                                 factorizations_kind=kind, factorizations_per_step=nonlinear,
                                 factor_scale=FEM_FILL_FACTOR, solve_scale=FEM_FILL_FACTOR,
                                 **({} if on_cudss else {'backend': 'cpu'}))
    missing = tuple(label for label, present in (
        ('adaptive sub-steps, error rejections and Newton retakes',
         bool((settings_values or {}).get(ADAPTIVE_TIME_STEP_SETTING)) or nonlinear),) if present)
    return te.combine((te.TimeEstimate(tuple(items), not_estimated=missing, dt_limit=time_step), linear))


def _steps_in_time(settings_values):
    """Always: backward Euler / BDF2 with dt_limit = time_step."""
    return True


def _scalar_outputs(settings_values, physics_spec):
    """The energy bookkeeping, then per enabled superconductor / conductor <name>_loss, _energy, _cycle_loss,
    _magnetization_x, _magnetization_y, per conductor also _current and _voltage."""
    names = ['input_energy', 'magnetic_energy', 'loss_energy', 'loss_power', 'numerical_dissipation',
             'energy_balance_error']
    for feature in physics_spec.features:
        if feature.enabled and feature.type in (SUPERCONDUCTOR_FEATURE, 'conductor'):
            names.extend(f'{feature.name}_{key}' for key in _REGION_KEYS)
            if feature.type == 'conductor':
                names.extend((f'{feature.name}_current', f'{feature.name}_voltage'))
    return tuple(names)


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    scheme = ('second-order backward differences' if (settings_values or {}).get('time_scheme') == 'bdf2'
              else 'backward Euler')
    return (f'Lowest-order edge (Whitney) elements on triangles for the in-plane magnetic field, {scheme} in time '
            'with a Newton loop per step on the superconductors and one multiplier per transport-current conductor.',
            [])


# ---- texts ----
_INSULATION_DESCRIPTION = ('Natural condition E_z = 0 on the selected outer faces: no flux crosses them (B . n stays '
                           '0). Not beside a conductor with a transport current (validation error).')
_PMC_DESCRIPTION = ('H_t = 0 held on the selected outer faces (ideal iron: field lines cross at right angles); wins '
                    'over the applied field there. Not beside a conductor with a transport current (validation '
                    'error); beside an external_field the held faces must close its circulation (else the build '
                    'raises).')
_EXTERNAL_FIELD_DESCRIPTION = (
    "Uniform applied flux density B0 f(t) = (B_x, B_y) x the waveform, selection 'all' only, one per physics: every "
    'outer face without a face feature holds H_t = B0 f(t) / mu0 (the exact edge circulation). Keep objects several '
    'object sizes from the faces (they hold the undisturbed field).')
_CONDUCTOR_DESCRIPTION = (
    'A conductor carrying a prescribed net current I(t) = current x the waveform along +z through the selected domains '
    '(in parallel: one voltage; superconducting or sigma_dc > 0 elements only, away from the window edge and other '
    'conductors), held by a Lagrange multiplier on the circulation of H around them; current 0: an isolated '
    'conductor whose eddy currents sum to zero. The outer faces hold, besides any external field, the field of a line '
    'current I(t) at its area centroid (exact for a round conductor, else up to the multipole fields: keep the faces '
    'well away), so every outer face must keep the default (validation error otherwise). Reports <feature>_current '
    '[A], _voltage [V] (the transport voltage along the thickness, -lambda x thickness; its power V I includes the '
    'stored-energy change), _loss [W], _energy [J], _cycle_loss [J] (AC loss of the last whole drive period), '
    '_magnetization_x / _y [A/m], and a table row per step.')
_SC_DESCRIPTION = (
    'E-J power-law superconductor over the selected domains: E = E_c (|J| / J_c)^n sign(J) per element (H formulation: '
    'J = curl H constant per element, the scalar tangent n E / J; no regularisation needed). Kim model J_c(B) = J_c0 / '
    '(1 + |B| / B_0) with B the element-mean B of the step start (one step lag) when kim_field > 0. Its materials need '
    'sigma_dc = 0 (a stabiliser is its own domain; join both in one conductor feature to share the transport '
    'current); not over another superconductor. A transport current comes from a conductor feature over it, otherwise '
    'it carries magnetisation (screening) currents only. Scalars <feature>_loss [W] (latest step), _energy [J], '
    '_cycle_loss [J] (the last whole common drive period, 0 before one), _magnetization_x / _y [A/m]; field J_ratio = '
    '|J| / J_c. Large n: small steps where the front moves (a failed Newton step is retaken shorter).')
_PROBE_DESCRIPTION = 'An element value (B, H, J_z, E_z, q_loss or J_ratio) at the point after every step.'
_SCALARS_HELP = (
    'Energy bookkeeping (cumulative, J, for the thickness): input_energy = sum dt (V I of the conductors + the work of '
    'the held boundary field h_held . R_held); magnetic_energy = (1/2) int mu H^2 dA; loss_energy = int int E . J dA dt '
    '(superconductors, normal conductors and the air resistivity); loss_power [W] at the latest step; '
    'numerical_dissipation = the algorithmic loss of the time scheme ((1/2) dH . mu dH per backward-Euler step); '
    'energy_balance_error = input_energy - magnetic_energy - loss_energy - numerical_dissipation (the Newton residual). '
    'Per enabled superconductor and conductor <feature>_loss [W], _energy [J], _cycle_loss [J] (the loss over the last '
    'whole common period of the drive waveforms, 0 before one), _magnetization_x / _y [A/m] (area mean of '
    '(y - y_c) J and -(x - x_c) J about its centroid); per conductor <feature>_current [A] and _voltage [V].')
_PHYSICS_DESCRIPTION = (
    'Time-domain magnetic fields in 2D (planar only) by the H formulation: the in-plane magnetic field on lowest-order '
    'edge elements of triangles, the current J_z = curl H constant per element, mu dH/dt + curl(rho(J) J) = 0. E-J '
    'power-law superconductors (with the Kim field dependence), normal conductors (sigma_dc, the out-of-plane '
    'conductivity), and air_resistivity in every other element; transport currents per conductor feature through a '
    'Lagrange multiplier on the circulation of H (giving its voltage); a uniform applied field held on the outer '
    'faces. Backward Euler or BDF2, optional adaptive steps; Newton with an exact line search per step, a failed step '
    'retaken shorter. Outputs: B, H, J_z, E_z, the loss density and J / J_c per element; AC loss per cycle, '
    'instantaneous loss and magnetisation per superconductor and conductor, transport voltages, the energy balance. '
    'Refused: tensor meshes and tetrahedra, axisymmetric models, mirror planes. Linear permeability only.')
_PHYSICS_SUMMARY = ('Time-domain magnetic fields in 2D by the H formulation, for superconductors (E-J power law) and '
                    'conductors with transport currents: AC losses, magnetisation and voltages.')

_FEATURES = (
    FeatureType('magnetic_insulation', 'Magnetic insulation', 'boundary_condition', 'boundary', allow_interior=False,
                summary='No magnetic flux crosses the selected outer faces.',
                description=_INSULATION_DESCRIPTION, apply=_apply_insulation, grids=_GRIDS),
    FeatureType('perfect_magnetic_conductor', 'Perfect magnetic conductor', 'boundary_condition', 'boundary',
                allow_interior=False,
                summary='Makes the magnetic field cross the selected outer faces at right angles.',
                description=_PMC_DESCRIPTION, apply=_apply_pmc, grids=_GRIDS),
    FeatureType('external_field', 'External magnetic field', 'domain_condition', 'domain', max_entities=1,
                params=(Param('B_x', 'float', 0.0, label='Applied flux density x', unit='T',
                              help='Amplitude times the waveform.', tip='Strength of the applied field along x.'),
                        Param('B_y', 'float', 1e-2, label='Applied flux density y', unit='T',
                              help='Amplitude times the waveform.', tip='Strength of the applied field along y.'),
                        *waveform_params()),
                summary='Applies a uniform magnetic field that changes in time, held on the outer faces.',
                description=_EXTERNAL_FIELD_DESCRIPTION, apply=_apply_external_field,
                validate=_validate_external_field, grids=_GRIDS),
    superconductor_feature(_GRIDS, description=_SC_DESCRIPTION),
    FeatureType('conductor', 'Transport-current conductor', 'domain_condition', 'domain', result_kind='table',
                params=(Param('current', 'float', 0.0, label='Current amplitude', unit='A',
                              help='Net current along +z, times the waveform (0: no net current).',
                              tip='Net current through the conductor; 0 for an isolated conductor.'),
                        *waveform_params()),
                summary='Imposes a net transport current through the selected domains and reports their voltage and '
                        'AC loss.',
                description=_CONDUCTOR_DESCRIPTION, apply=_apply_conductor, result=_conductor_result,
                validate=_validate_waveform, grids=_GRIDS),
    FeatureType('probe', 'Magnetic probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                params=(Param('component', 'choice', 'B_abs', label='Quantity',
                              choices=('B_abs', 'B_x', 'B_y', 'H_x', 'H_y', 'J_z', 'E_z', 'q_loss', 'J_ratio'),
                              choice_labels=tuple((name, MAGNETIC_H_FIELD_INFOS[name].label)
                                                  for name in ('B_abs', 'B_x', 'B_y', 'H_x', 'H_y', 'J_z', 'E_z',
                                                               'q_loss', 'J_ratio')),
                              help='Sampled after every step.', tip='Quantity recorded at the point.'),),
                result_kind='timeseries',
                summary='Records a magnetic quantity at a point after every time step.',
                description=_PROBE_DESCRIPTION, apply=_apply_probe, result=_probe_result,
                validate=validate_points_inside, grids=_GRIDS),
)

_FIELD_INFOS = tuple(MAGNETIC_H_FIELD_INFOS.values())

MAGNETIC_FIELDS_H_TRANSIENT = PhysicsType(
    name=MAGNETIC_H_TYPE_NAME,
    label='Magnetic Fields, H Formulation (Transient)',
    default_instance_name='magnetic',
    family='',
    group='electrical',
    dimensions=(2,),
    spaces_2d=('planar',),
    description=_PHYSICS_DESCRIPTION,
    summary=_PHYSICS_SUMMARY,
    settings=_SETTINGS,
    features=_FEATURES,
    material_properties=_MATERIAL_PROPERTIES,
    material_schema=dict(MAGNETIC_AC_SCHEMA),
    state_fields=_FIELD_INFOS,
    output_fields=_FIELD_INFOS,
    supported_studies=(TIME_DEPENDENT_STUDY,),
    default_study={'type': TIME_DEPENDENT_STUDY, 'settings': {'duration': 0.04}},
    uses_dispersion=False,
    create=_create,
    steps_in_time=_steps_in_time,
    validate=_validate_h,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    scalar_outputs=_scalar_outputs,
    scalar_outputs_help=_SCALARS_HELP,
    solver_roles={'linear': MAGNETIC_H_LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # host-assembled system; the float32 element fields on the Domain's xp
    grids=_GRIDS,
    mesh_method=_mesh_method,
)


def _selftest_cases():
    """The magnetic_fields_h_transient SelfTestCases (imported on the first registry.selftests())."""
    from .selftests_h_formulation import H_FORMULATION_SELFTEST_CASES
    return H_FORMULATION_SELFTEST_CASES


def register(registry):
    """The magnetic_fields_h_transient type, then its selftest loader."""
    registry.register_physics(MAGNETIC_FIELDS_H_TRANSIENT)
    registry.register_selftests(_selftest_cases)
