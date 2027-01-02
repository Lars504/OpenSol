"""Model-layer definition of 'coefficient_form_pde' (equation-based modelling, coefficient-form PDE):
settings, features (coefficients, Dirichlet, flux, initial values, probe, eigenvalue table), validation of the
coefficient expressions, the memory estimate and the selftests. Loaded lazily by the registry
(physics/pde/__init__.py must not import it)."""
import math
from dataclasses import replace

import numpy as np

from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT32_BYTES, FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES, MemoryEstimate, solver_item
from ...core.monitors import probe_result
from ...fem.diffusion import lagrange_entries_per_dof, window_face_edges
from ...model.definition_helpers import (DISCRETIZATION_PARAM, element_order, eigen_role, validate_points_inside,
                                         face_conflicts, held_face_issues)
from ...model.expressions import FIELD_COORDINATE_NAMES, ExpressionError, compile_expression, error_message
from ...model.schema import (EIGENFREQUENCY_STUDY, STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param,
                             PhysicsType, feature_path)
from ...solvers.direct_estimates import mesh_superlu_bytes
from ...solvers.host_direct import HOST_DIRECT_DOUBLE_BACK_ENDS
from ...solvers.roles import SolverRole
from .coefficients import (ALL_COEFFICIENTS, COUPLED_SLOTS, MAX_VARIABLES, VARIABLE_NAMES, coefficient_names,
                           is_unset, solution_names)
from .definition_time import pde_time_estimate
from .renderer import ALL_FIELD_INFOS
from .solver import NONLINEAR_METHODS, TIME_MODES, TIME_SCHEMES, CoefficientFormPDEPhysics

TYPE_NAME = 'coefficient_form_pde'
_GRIDS = (TRIANGLE_MESH, TETRAHEDRON_MESH)
PDE_LINEAR_ROLE = SolverRole('general', 'sparse_direct', precisions=('double',),
                             setting_choices={'back_end': ('auto', 'scipy_splu', 'cudss') + HOST_DIRECT_DOUBLE_BACK_ENDS})
_COEFFICIENTS_FEATURE = 'coefficients'

# ---- settings ----
_SETTINGS = (
    Param('n_variables', 'int', 1, label='Dependent variables', min=1, max=MAX_VARIABLES,
          help=f"Number of dependent variables, named {', '.join(VARIABLE_NAMES)} in that order (one equation each; "
               'their gradients are ux, uy, uz, vx, ... and their time derivatives ut, vt, wt).',
          tip='How many unknown fields the equation system has: 1 solves for u, 2 for u and v, 3 for u, v and w.'),
    DISCRETIZATION_PARAM,
    Param('time_mode', 'choice', 'stationary', label='Time dependence', choices=TIME_MODES,
          choice_labels=(('stationary', 'Stationary'), ('transient', 'Transient')),
          help="stationary: solve without the time terms at every step; transient: d_a / e_a time terms, stepped by "
               "time_step in a time_dependent study (any other study solves the stationary problem).",
          tip='Whether the time derivatives (d_a and e_a terms) take part. Only a Time dependent study steps in time.'),
    Param('time_step', 'float', 1e-3, label='Time step', unit='s', min=0.0, min_exclusive=True,
          visible_if=(('time_mode', ('transient',)),),
          help='Largest step (dt_limit); BDF steps restart at first order after a step-size change.',
          tip='Largest time step of the transient solve.'),
    Param('time_scheme', 'choice', 'bdf2', label='First-order time scheme', choices=TIME_SCHEMES,
          choice_labels=(('bdf2', 'BDF2 (second order)'), ('bdf1', 'Backward Euler (first order)')),
          visible_if=(('time_mode', ('transient',)),),
          help='Scheme of the equations with d_a only (equations with e_a always step by Newmark average '
               'acceleration, unconditionally stable and second order, no numerical damping).',
          tip='Time integration of first-order (diffusion-like) equations.'),
    Param('nonlinear_method', 'choice', 'newton', label='Nonlinear solver', choices=NONLINEAR_METHODS,
          choice_labels=(('newton', 'Newton'), ('picard', 'Picard (fixed point)')),
          help='newton: exact derivatives of the equation structure plus finite-difference derivatives of the '
               'coefficients that use the solution (quadratic convergence); picard: the coefficients lagged at the last '
               'iterate (linear convergence, more robust far from the solution). A problem whose coefficients use no '
               'solution name is linear and solves in one step either way.',
          tip='How nonlinear coefficients (those that use u or its gradient) are iterated.'),
    Param('tolerance', 'float', 1e-8, label='Relative tolerance', min=0.0, min_exclusive=True, max=1e-2,
          help='Nonlinear iterations stop once max |step| <= tolerance * max |u| over the free unknowns.',
          tip='Stopping tolerance of the nonlinear iterations.'),
    Param('max_iterations', 'int', 25, label='Maximum iterations', min=1, max=1000,
          help='Nonlinear iterations per solve or time step; not converged then: the run fails (error).',
          tip='Largest number of nonlinear iterations per solve.'),
    Param('damping', 'float', 1.0, label='Damping factor', min=0.0, min_exclusive=True, max=1.0,
          help='Fraction of each nonlinear step taken (1 = full Newton); lower it for hard nonlinearities.',
          tip='Fraction of each nonlinear step that is taken; 1 is the full step.'),
    Param('eigen_shift', 'float', 0.0, label='Eigenvalue search shift',
          help='Eigenfrequency study: the eigenvalues lambda of K x = lambda M x nearest this value (M from e_a when '
               'any equation has e_a, then lambda = omega^2; else from d_a, lambda a decay rate).',
          tip='The eigenvalues closest to this value are found.'),
)

# ---- features ----
_EQUATION_PARAM = Param('equation', 'int', 1, label='Equation', min=1, max=MAX_VARIABLES,
                        help='Equation / dependent variable this feature acts on (1 = u, 2 = v, 3 = w).',
                        tip='Which equation (and unknown) this applies to: 1 for u, 2 for v, 3 for w.')
_COEFFICIENT_HELP = {
    'c': 'Diffusion coefficient (isotropic): the c_ab components override its diagonal entries. With d_a, c = 0 on a '
         'part beside c > 0 lets the solution undershoot there (a warning says so): leave that part out instead.',
    'c_xx': 'Diffusion tensor xx (empty: c).', 'c_yy': 'Diffusion tensor yy (empty: c).',
    'c_zz': 'Diffusion tensor zz (empty: c; 3D only).', 'c_xy': 'Diffusion tensor xy = yx (empty: 0).',
    'c_xz': 'Diffusion tensor xz = zx (3D only).', 'c_yz': 'Diffusion tensor yz = zy (3D only).',
    'alpha_x': 'Conservative convection coefficient alpha, x.', 'alpha_y': 'alpha, y.', 'alpha_z': 'alpha, z (3D).',
    'gamma_x': 'Conservative flux source gamma, x.', 'gamma_y': 'gamma, y.', 'gamma_z': 'gamma, z (3D).',
    'beta_x': 'Convection coefficient beta, x.', 'beta_y': 'beta, y.', 'beta_z': 'beta, z (3D).',
    'a': 'Absorption coefficient.', 'f': 'Source term.',
    'd_a': 'Damping / mass coefficient of the first time derivative.',
    'e_a': 'Mass coefficient of the second time derivative.'}
_COEFFICIENT_DEFAULTS = {'c': '1', 'f': '0'}
_NAMES_TEXT = ('parameters, x, y (z in 3D), t, the dependent variables (u, v, w) and their gradients (ux, uy, uz, vx, '
               '...), and the coupled sources coupled_1..3 (per element, written by a coupling)')
_COEFFICIENT_PARAMS = (_EQUATION_PARAM,) + tuple(
    Param(name, 'str', _COEFFICIENT_DEFAULTS.get(name, ''), label=name,
          help=f'{_COEFFICIENT_HELP[name]} Expression of {_NAMES_TEXT}; empty = 0.',
          tip=f'{_COEFFICIENT_HELP[name]} May use x, y, t, u and its gradient, and parameters; empty means 0.')
    for name in ALL_COEFFICIENTS)


def _apply_coefficients(ctx, solver, feature_spec, values, selection):
    texts = {name: values[name] for name in ALL_COEFFICIENTS if not is_unset(values[name])}
    solver.add_coefficients(feature_spec.name, values['equation'] - 1, ctx.domain_mask(selection.entities), texts)


def _boundary_entities(ctx, solver, selection):
    """Mesh edges (triangles: the window edge of outer faces + object outlines) or faces (tetrahedra) of a boundary
    selection."""
    if ctx.domain.grid_kind == TETRAHEDRON_MESH:
        return ctx.boundary_faces(selection.entities)
    parts = [window_face_edges(ctx.domain.mesh, face) for face in selection.outer_faces]
    if selection.objects:
        parts.append(ctx.boundary_edges(selection.objects))
    return np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int64)


def _apply_dirichlet(ctx, solver, feature_spec, values, selection):
    solver.add_dirichlet(feature_spec.name, values['equation'] - 1, _boundary_entities(ctx, solver, selection),
                         values['value'])


def _apply_flux(ctx, solver, feature_spec, values, selection):
    solver.add_flux(feature_spec.name, values['equation'] - 1, _boundary_entities(ctx, solver, selection),
                    values['g'], values['q'])


def _apply_initial_values(ctx, solver, feature_spec, values, selection):
    solver.add_initial_values(values['equation'] - 1, ctx.domain_mask(selection.entities), values['value'],
                              values['rate'])


def _apply_probe(ctx, solver, feature_spec, values, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"pde_probe '{feature_spec.name}' needs exactly one point object, got "
                         f'{len(selection.objects)}')
    variable = VARIABLE_NAMES.index(values['variable'])
    if ctx.domain.grid_kind == TETRAHEDRON_MESH:
        return solver.add_probe_at(variable, ctx.point_position(selection.objects[0]))
    return solver.add_probe_node(variable, ctx.point_node(selection.objects[0]))


def _probe_result(session, solver, probe, feature_spec, options):
    return probe_result(probe, unit='')


def _apply_eigenvalue_table(ctx, solver, feature_spec, values, selection):
    return feature_spec.name


EIGENVALUE_COLUMNS = ('number', 'lambda_real', 'lambda_imag', 'frequency')
EIGENVALUE_UNITS = ('', '', '', 'Hz')


def _eigenvalue_table_result(session, solver, monitor, feature_spec, options):
    """Rows (number, Re lambda, Im lambda, frequency sqrt(Re lambda) / 2 pi for e_a eigenvalues, else NaN)."""
    if solver.eigen_solve is None:
        raise ValueError(f"eigenvalue_table '{feature_spec.name}': not solved yet (run an eigenfrequency study)")
    rows = [[number, resonance.value.real, resonance.value.imag, resonance.frequency]
            for number, resonance in enumerate(solver.eigen_solve.resonances, start=1)]
    return {'kind': 'table', 'columns': list(EIGENVALUE_COLUMNS), 'units': list(EIGENVALUE_UNITS), 'rows': rows,
            'selected_resonance': solver.selected_resonance, 'eigenvalue_kind': solver.eigen_solve.info['kind'],
            'warnings': list(solver.eigen_solve.info['warnings'])}


# ---- validation (CPU only) ----
def _settings(vctx, physics_spec):
    """Resolved settings of the physics by its own type's settings (the shared features of general_form_pde /
    weak_form_pde call this too: resolving them by these settings would fail and leave n_variables at 1)."""
    try:
        params = vctx.registry.physics_type(physics_spec.type).settings
    except KeyError:
        params = _SETTINGS
    return vctx.values(params, physics_spec.settings) or {}


def _dimension(vctx) -> int:
    return 3 if vctx.spec.is_3d else 2


def _check_text(vctx, path, label, text, allowed, what) -> list:
    """Errors for an expression that does not compile or names something outside `allowed`."""
    if is_unset(text):
        return []
    try:
        expression = compile_expression(str(text))
        expression.check_names(allowed, what)
    except ExpressionError as error:
        return [Issue('error', path, f'{label}: {error_message(error)}')]
    return []


def _base_names(vctx) -> set:
    return set(vctx.parameters) | {'t'} | set(FIELD_COORDINATE_NAMES if vctx.spec.is_3d else ('x', 'y'))


def _equation_issues(vctx, physics_spec, feature_spec, values) -> tuple:
    """(issues, n_variables) of the equation number against the physics' n_variables."""
    n_variables = _settings(vctx, physics_spec).get('n_variables', 1)
    if values['equation'] > n_variables:
        return [Issue('error', feature_path(physics_spec, feature_spec),
                      f"equation {values['equation']} but the physics has n_variables = {n_variables}")], n_variables
    return [], n_variables


def _validate_coefficients(vctx, physics_spec, feature_spec, values):
    issues, n_variables = _equation_issues(vctx, physics_spec, feature_spec, values)
    path = feature_path(physics_spec, feature_spec)
    dimension = _dimension(vctx)
    allowed = _base_names(vctx) | set(solution_names(n_variables, dimension)) | set(COUPLED_SLOTS)
    own = coefficient_names(dimension)
    for name in ALL_COEFFICIENTS:
        text = values[name]
        if name not in own and not is_unset(text):
            issues.append(Issue('error', path, f"coefficient '{name}' needs a 3D model (leave it empty in 2D)"))
            continue
        issues += _check_text(vctx, path, f"coefficient '{name}'", text, allowed, f'a coefficient may use {_NAMES_TEXT}')
    return issues


def _validate_dirichlet(vctx, physics_spec, feature_spec, values):
    issues, _ = _equation_issues(vctx, physics_spec, feature_spec, values)
    return issues + _check_text(vctx, feature_path(physics_spec, feature_spec), 'value', values['value'],
                                _base_names(vctx), 'a Dirichlet value may use parameters, x, y (z) and t')


def _validate_flux(vctx, physics_spec, feature_spec, values):
    issues, n_variables = _equation_issues(vctx, physics_spec, feature_spec, values)
    allowed = _base_names(vctx) | set(VARIABLE_NAMES[:n_variables])
    path = feature_path(physics_spec, feature_spec)
    for name in ('g', 'q'):
        issues += _check_text(vctx, path, name, values[name], allowed,
                              'g and q may use parameters, x, y (z), t and the dependent variables (no gradients)')
    return issues


def held_flux_issues(vctx, physics_spec) -> list:
    """Warnings of a flux feature on an outer face where a dirichlet feature holds the variable of its equation."""
    return held_face_issues(vctx, physics_spec, ('dirichlet',), ('flux',), 'its variable',
                            same=lambda holder, flux: (holder.params.get('equation', 1)
                                                       == flux.params.get('equation', 1)))


def held_value_conflicts(vctx, physics_spec, path) -> list:
    """Two dirichlet features of one equation on one outer face or object outline (face_conflicts)."""
    held = [feature for feature in physics_spec.features if feature.type == 'dirichlet']
    return [issue for equation in dict.fromkeys(feature.params.get('equation', 1) for feature in held)
            for issue in face_conflicts(vctx, replace(physics_spec, features=[
                feature for feature in held if feature.params.get('equation', 1) == equation]), ('dirichlet',), path,
                holds=lambda feature: True)]


def _validate_initial_values(vctx, physics_spec, feature_spec, values):
    issues, _ = _equation_issues(vctx, physics_spec, feature_spec, values)
    allowed = set(vctx.parameters) | set(FIELD_COORDINATE_NAMES if vctx.spec.is_3d else ('x', 'y'))
    path = feature_path(physics_spec, feature_spec)
    for name in ('value', 'rate'):
        issues += _check_text(vctx, path, name, values[name], allowed,
                              'initial values may use parameters and x, y (z)')
    return issues


def _validate_probe(vctx, physics_spec, feature_spec, values):
    n_variables = _settings(vctx, physics_spec).get('n_variables', 1)
    issues = validate_points_inside(vctx, physics_spec, feature_spec, values)
    if values['variable'] not in VARIABLE_NAMES[:n_variables]:
        issues.append(Issue('error', feature_path(physics_spec, feature_spec),
                            f"variable '{values['variable']}' but the physics has n_variables = {n_variables}"))
    return issues


def _validate(vctx, physics_spec, settings_values):
    """Mesh kind, a coefficients feature per equation, name clashes with parameters, the time / eigen terms the
    study needs."""
    path = ('physics', physics_spec.name)
    issues = held_flux_issues(vctx, physics_spec) + held_value_conflicts(vctx, physics_spec, path)
    mesh_spec = vctx.spec.find_mesh(physics_spec)
    if mesh_spec is not None and mesh_spec.kind not in _GRIDS:
        issues.append(Issue('error', path, f"{TYPE_NAME} needs a triangle (2D) or tetrahedron (3D) mesh; mesh "
                                           f"'{mesh_spec.name}' is a {mesh_spec.kind} mesh (set its kind to "
                                           "'triangles' / 'tetrahedra')"))
    n_variables = settings_values.get('n_variables', 1)
    dimension = _dimension(vctx)
    reserved = set(solution_names(n_variables, dimension)) | set(COUPLED_SLOTS)
    clashes = sorted(reserved & set(vctx.parameters))
    if clashes:
        issues.append(Issue('error', path, f"parameters {', '.join(clashes)} clash with the {TYPE_NAME} names of the "
                                           'dependent variables / coupled sources: rename them'))
    equations, orders, kinds = set(), {}, set()
    for feature in physics_spec.features:
        if not feature.enabled or feature.type != _COEFFICIENTS_FEATURE:
            continue
        values = vctx.values(_COEFFICIENT_PARAMS, feature.params)
        if values is None:
            continue
        equations.add(values['equation'])
        order = 2 if not is_unset(values['e_a']) else (1 if not is_unset(values['d_a']) else 0)
        orders[values['equation']] = max(orders.get(values['equation'], 0), order)
        kinds |= {name for name in ('d_a', 'e_a') if not is_unset(values[name])}
    missing = [str(number) for number in range(1, n_variables + 1) if number not in equations]
    if missing:
        issues.append(Issue('error', path, f"no enabled '{_COEFFICIENTS_FEATURE}' feature for equation(s) "
                                           f"{', '.join(missing)}: add one per equation on the domains to solve"))
    if vctx.study_type == EIGENFREQUENCY_STUDY and equations:
        if not all(orders.get(number, 0) >= 1 for number in range(1, n_variables + 1)):
            issues.append(Issue('error', path, 'an eigenfrequency (eigenvalue) study needs d_a or e_a on every '
                                               'equation (the mass matrix M of K x = lambda M x)'))
        if len(kinds) > 1:
            issues.append(Issue('error', path, 'an eigenfrequency (eigenvalue) study takes d_a or e_a terms, not both '
                                               '(a damped or mixed-order system is a quadratic eigenvalue problem)'))
    if (vctx.study_type == TIME_DEPENDENT_STUDY and settings_values.get('time_mode') == 'transient'
            and equations and not any(orders.values())):
        issues.append(Issue('warning', path, 'time_mode transient but no equation has d_a or e_a: every step '
                                             'solves the stationary problem'))
    return issues


# ---- memory estimate ----
def _memory_estimate(settings_values, mesh, context):
    """Host: the interleaved Jacobian CSR (pattern data, its free restriction, a factor input copy), the slot map of
    the FixedPatternCsr (int32 per block entry), the value / rate / history vectors and the SuperLU factor (counted
    fill) on the 'linear' job; device: the float32 per-element state."""
    order = element_order(settings_values)
    n_variables = int(settings_values.get('n_variables', 1))
    dimension = 3 if mesh.kind == TETRAHEDRON_MESH else 2
    n_dofs = int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0)
    unknowns = n_variables * n_dofs
    entries = int(lagrange_entries_per_dof(mesh, order) * n_dofs * n_variables ** 2)
    local = {(2, 1): 3, (2, 2): 6, (3, 1): 4, (3, 2): 10}[(dimension, order)]
    block_entries = int(mesh.n_elements) * (local * n_variables) ** 2
    csr = FLOAT64_CSR_ENTRY_BYTES * entries
    host_items = [('Jacobian CSR (pattern data, free restriction, factor input)', 3 * csr),
                  ('FixedPatternCsr slot map (int32 per element block entry)', 4 * block_entries),
                  ('unknown vectors (values, rates, history, residual: 8 x float64)', 8 * FLOAT64_BYTES * unknowns),
                  (solver_item('linear', 'host SuperLU factor L + U (float64, counted fill)'),
                   mesh_superlu_bytes(mesh, order, unknowns, entries, components=n_variables))]
    n_fields = n_variables * (2 + dimension) + len(COUPLED_SLOTS)
    items = [(f'element state ({n_fields} x float32)', n_fields * FLOAT32_BYTES * int(mesh.n_elements))]
    return MemoryEstimate.from_items(items, host_items=host_items)


# ---- type ----
_DESCRIPTION = (
    'Equation-based modelling (coefficient-form PDE): for each of n_variables dependent variables u, v, w solve '
    'e_a u_tt + d_a u_t + div(-c grad u - alpha u + gamma) + beta . grad u + a u = f with coefficients that are '
    'expressions of parameters, x, y (z), t, every dependent variable and its gradient (ux, uy, ...) and the coupled '
    'sources coupled_1..3 (per element; written by a coupling such as field_transfer from any physics). Coefficients '
    'per domain and equation (coefficients feature; later features win on overlaps; every equation needs '
    'coefficients on the same domains, the solved domain = their union inside the window). Boundaries: Dirichlet u = '
    'value, flux n . (c grad u + alpha u - gamma) = g - q u (g, q may use the dependent variables), the rest '
    'insulated (zero flux); object outlines inside the solved domain act as interior boundaries. Lagrange P1 / P2 on '
    'triangles (isoparametric P2 on curved edges) and P1 / P2 on tetrahedra (straight elements). Nonlinear '
    'coefficients: Newton (finite-difference coefficient derivatives) or Picard; time: BDF1 / BDF2 (d_a) and Newmark '
    'average acceleration (e_a; initial acceleration from the equation); eigenfrequency study: K x = lambda M x '
    'nearest eigen_shift (M from e_a, lambda = omega^2, else d_a), Dirichlet boundaries homogeneous, K the Jacobian '
    'at the current state. Fields: u (nodal) and per element ux, uy (uz) and ut, likewise v and w, plus the coupled '
    'slots; they serve as state fields of couplings and expressions of other physics (field_transfer source_field '
    "'u', material expressions '<physics>_u'). A moving_mesh coupling (moving_mesh_deformation) re-assembles it on "
    'the deformed mesh (ALE; transient d_a equations add the mesh-velocity convection -d_a w . grad u, first order in '
    'time; e_a equations refuse a moving mesh); the fields render on the reference mesh and ut is the rate at the '
    'moving nodes. Tensor (rectangular-cell) meshes are not '
    'supported: use a triangles / tetrahedra mesh.')


def _create(ctx, physics_spec, values):
    if ctx.domain.grid_kind not in _GRIDS:
        raise ValueError(f"{TYPE_NAME} '{physics_spec.name}' needs a triangles or tetrahedra mesh")
    runtimes = ctx.solvers(physics_spec.name)
    transient = values['time_mode'] == 'transient'
    return CoefficientFormPDEPhysics(
        ctx.domain, values['n_variables'], element_order(values), time_mode=values['time_mode'],
        time_step=values['time_step'] if transient else math.inf, time_scheme=values['time_scheme'],
        nonlinear_method=values['nonlinear_method'], tolerance=values['tolerance'],
        max_iterations=values['max_iterations'], damping=values['damping'], eigen_shift=values['eigen_shift'],
        parameters=ctx.parameters, linear_solver=runtimes.get('linear'), eigen_solver=runtimes.get('eigen'))


_FEATURES = (
    FeatureType(_COEFFICIENTS_FEATURE, 'PDE coefficients', 'domain_condition', 'domain', params=_COEFFICIENT_PARAMS,
                summary='Sets the coefficients of one equation on the selected domains.',
                description='Coefficients of equation `equation` on the selected domains (expressions, empty = 0; '
                            'c = 1 and f = 0 by default). The solved domain is the union of every coefficients '
                            'feature; later features win where they overlap.',
                apply=_apply_coefficients, validate=_validate_coefficients, grids=_GRIDS),
    FeatureType('dirichlet', 'Dirichlet boundary', 'boundary_condition', 'boundary',
                params=(_EQUATION_PARAM, Param('value', 'str', '0', label='Value',
                                               help='Prescribed value: expression of parameters, x, y (z), t.',
                                               tip='Value of the unknown on the selected boundaries.')),
                summary='Prescribes the value of the unknown on the selected boundaries.',
                description='u = value on the selected outer faces and object outlines (the dofs on them); later '
                            'features win on shared dofs; re-evaluated at every solve when it uses t (or x, y on a '
                            'moving mesh).',
                apply=_apply_dirichlet, validate=_validate_dirichlet, grids=_GRIDS),
    FeatureType('flux', 'Flux / source boundary', 'boundary_condition', 'boundary',
                params=(_EQUATION_PARAM,
                        Param('g', 'str', '0', label='Boundary flux g',
                              help='Inward flux g of n . (c grad u + alpha u - gamma) = g - q u.',
                              tip='Flux into the domain through the boundary.'),
                        Param('q', 'str', '0', label='Boundary absorption q',
                              help='Robin coefficient q of g - q u (q > 0 anchors the solution like a Dirichlet '
                                   'boundary).',
                              tip='Coefficient of the unknown in the boundary flux (a Robin condition).')),
                summary='Prescribes the flux through the selected boundaries (Neumann or Robin).',
                description='n . (c grad u + alpha u - gamma) = g - q u on the selected boundaries (n out of the '
                            'domain); g and q may use parameters, x, y (z), t and the dependent variables (Newton '
                            'derivatives by finite differences). On an interior outline: a line source g - q u.',
                apply=_apply_flux, validate=_validate_flux, grids=_GRIDS),
    FeatureType('initial_values', 'Initial values', 'domain_condition', 'domain',
                params=(_EQUATION_PARAM,
                        Param('value', 'str', '0', label='Initial value',
                              help='u at t = 0 (and the start of a nonlinear stationary solve): expression of '
                                   'parameters, x, y (z).',
                              tip='Starting value of the unknown.'),
                        Param('rate', 'str', '0', label='Initial rate', help='u_t at t = 0 (equations with e_a).',
                              tip='Starting time derivative of the unknown (second-order equations).')),
                summary='Sets the starting value (and rate) of the unknown on the selected domains.',
                description='Interpolated at the dofs of the selected elements before the first solve; Dirichlet '
                            'values override it on their boundaries.',
                apply=_apply_initial_values, validate=_validate_initial_values, grids=_GRIDS),
    FeatureType('pde_probe', 'Value probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                params=(Param('variable', 'choice', 'u', label='Variable', choices=VARIABLE_NAMES,
                              help='Dependent variable recorded.', tip='Which unknown to record.'),),
                result_kind='timeseries',
                summary='Records the value of a dependent variable at a point after every solve or time step.',
                description='Value at the point (triangles: its mesh node; tetrahedra: evaluated in its element); one '
                            'sample per solve / time step (float32).',
                apply=_apply_probe, result=_probe_result, validate=_validate_probe, grids=_GRIDS),
    FeatureType('eigenvalue_table', 'Eigenvalue table', 'monitor', None, result_kind='table',
                summary='Lists the eigenvalues of an eigenfrequency study.',
                description=f"Columns {', '.join(EIGENVALUE_COLUMNS)}: lambda nearest eigen_shift first; frequency = "
                            'sqrt(Re lambda) / 2 pi for e_a eigenvalues (NaN for d_a decay rates).',
                apply=_apply_eigenvalue_table, result=_eigenvalue_table_result, grids=_GRIDS,
                result_studies=(EIGENFREQUENCY_STUDY,)),
)

COEFFICIENT_FORM_PDE = PhysicsType(
    name=TYPE_NAME,
    label='Coefficient form PDE',
    default_instance_name='pde',
    description=_DESCRIPTION,
    summary='Solves a partial differential equation you write yourself, by choosing its coefficients (diffusion, '
            'convection, absorption, sources and time terms) as expressions.',
    settings=_SETTINGS,
    features=_FEATURES,
    state_fields=tuple(ALL_FIELD_INFOS.values()),
    output_fields=tuple(ALL_FIELD_INFOS.values()),
    source_slots={slot: ('', f"value per element readable as '{slot}' in the coefficients") for slot in COUPLED_SLOTS},
    supported_studies=(STATIONARY_STUDY, TIME_DEPENDENT_STUDY, EIGENFREQUENCY_STUDY),
    default_study={'type': STATIONARY_STUDY},
    create=_create,
    validate=_validate,
    memory_estimate=_memory_estimate,
    time_estimate=pde_time_estimate,
    steps_in_time=lambda settings_values: settings_values.get('time_mode') == 'transient',
    dimensions=(2, 3),
    solver_roles={'linear': PDE_LINEAR_ROLE, 'eigen': eigen_role((EIGENFREQUENCY_STUDY,))},
    backends=('gpu', 'cpu'),   # host numpy assembly and factor; state arrays on the Domain's xp
    grids=_GRIDS,
)


def _selftest_cases():
    from .selftests import SELFTEST_CASES
    return SELFTEST_CASES


def register(registry):
    """The coefficient_form_pde type and the selftest loader, then the
    general_form_pde and weak_form_pde types (definition_forms.register; imported here: it imports this module)."""
    from .definition_forms import register as register_forms
    registry.register_physics(COEFFICIENT_FORM_PDE)
    registry.register_selftests(_selftest_cases)
    register_forms(registry)
