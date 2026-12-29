"""Model-layer definitions of 'general_form_pde' (e_a u_tt + d_a u_t + div(Gamma) = F with user flux and source
expressions) and 'weak_form_pde' (weak expressions with test(), grad(), dot(), weak boundary terms and weak
constraints by Lagrange multipliers): settings (those of coefficient_form_pde without the nonlinear method),
features, validation through the same compile functions as the solver (physics/pde/forms.py), the template and the
selftests. Registered by definition.register (this module imports definition)."""
import math
from dataclasses import replace

from ...model.definition_helpers import element_order, eigen_role
from ...model.expressions import ExpressionError, error_message
from ...model.schema import (EIGENFREQUENCY_STUDY, STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param,
                             PhysicsType, feature_path)
from ...solvers.sparse_direct import CUDSS_BACK_ENDS
from .coefficients import COUPLED_SLOTS, MAX_VARIABLES, VARIABLE_NAMES, time_derivative_names
from .definition import (_EQUATION_PARAM, _FEATURES, _GRIDS, _SETTINGS, PDE_LINEAR_ROLE, _boundary_entities,
                         _dimension, _equation_issues, _memory_estimate, _settings, held_flux_issues)
from .definition_time import pde_time_estimate
from .form_solver import FormPDEPhysics
from .forms import (BOUNDARY_NAMES_TEXT, DOMAIN_NAMES_TEXT, GENERAL_TEXTS, TEST_PREFIX, VALUE_NAMES_TEXT,
                    boundary_names, check_names, compile_constraint, compile_general, compile_weak, domain_names,
                    reserved_names, second_rate_names)
from .renderer import ALL_FIELD_INFOS
from .selftests_forms import WEAK_TEMPLATE_DESCRIPTION, WEAK_TEMPLATE_LABEL, weak_template_spec

GENERAL_TYPE_NAME = 'general_form_pde'
WEAK_TYPE_NAME = 'weak_form_pde'
_GENERAL_FEATURE = 'general_form'
_WEAK_FEATURE = 'weak_contribution'
_BOUNDARY_FEATURE = 'weak_boundary'
_CONSTRAINT_FEATURE = 'weak_constraint'
_SHARED = {feature.name: feature for feature in _FEATURES}


# ---- settings ----
def _form_settings(rate_terms) -> tuple:
    """coefficient_form_pde settings without nonlinear_method (Newton with the exact Jacobian), the time help texts
    naming `rate_terms` (the time-derivative terms of the type)."""
    settings = []
    for param in _SETTINGS:
        if param.name == 'nonlinear_method':
            continue
        if param.name == 'time_mode':
            param = replace(param, help=f'stationary: solve without the time terms ({rate_terms} = 0) at every '
                                        f'step; transient: {rate_terms} terms, stepped by time_step in a '
                                        'time_dependent study (any other study solves the stationary problem).',
                            tip='Whether the time-derivative terms take part. Only a Time dependent study steps in '
                                'time.')
        elif param.name == 'time_scheme':
            param = replace(param, help='Scheme of the variables with first time derivatives only (variables with '
                                        'second time derivatives always step by Newmark average acceleration, '
                                        'unconditionally stable and second order, no numerical damping).',
                            tip='Time integration of first-order (diffusion-like) equations.')
        elif param.name == 'tolerance':
            param = replace(param, help='Newton iterations (exact Jacobian of the expressions) stop once max |step| '
                                        '<= tolerance * max |u| over the free unknowns; a problem whose Jacobian '
                                        'reads no solution name is linear and solves in one step.')
        elif param.name == 'eigen_shift':
            param = replace(param, help='Eigenfrequency study: the eigenvalues lambda of K x = lambda M x nearest this '
                                        'value (M from the second time-derivative terms, then lambda = omega^2; else '
                                        'from the first ones, lambda a decay rate).')
        settings.append(param)
    return tuple(settings)


_GENERAL_SETTINGS = _form_settings('d_a, e_a')
_WEAK_SETTINGS = _form_settings('ut, utt')


# ---- features ----
def _general_texts(values) -> dict:
    return {key: values[key] for key in GENERAL_TEXTS}


def _apply_general(ctx, solver, feature_spec, values, selection):
    terms = compile_general(_general_texts(values), values['equation'] - 1, solver.n_variables, solver.dimension,
                            label=f"general_form '{feature_spec.name}'")
    solver.add_form(feature_spec.name, ctx.domain_mask(selection.entities), terms, replace=True)


def _apply_weak(ctx, solver, feature_spec, values, selection):
    terms = compile_weak(values['weak'], solver.n_variables, solver.dimension, False,
                         f"weak_contribution '{feature_spec.name}'")
    solver.add_form(feature_spec.name, ctx.domain_mask(selection.entities), terms)


def _apply_weak_boundary(ctx, solver, feature_spec, values, selection):
    terms = compile_weak(values['weak'], solver.n_variables, solver.dimension, True,
                         f"weak_boundary '{feature_spec.name}'")
    solver.add_boundary_form(feature_spec.name, _boundary_entities(ctx, solver, selection), terms)


def _apply_constraint(ctx, solver, feature_spec, values, selection):
    multiplier = VARIABLE_NAMES.index(values['multiplier'])
    terms, constrained = compile_constraint(values['constraint'], multiplier, solver.n_variables, solver.dimension,
                                            f"weak_constraint '{feature_spec.name}'")
    solver.add_constraint(feature_spec.name, _boundary_entities(ctx, solver, selection), multiplier, terms,
                          constrained)
    return feature_spec.name


CONSTRAINT_COLUMNS = ('multiplier_integral', 'constraint_rms')


def _constraint_result(session, solver, name, feature_spec, options):
    """One table row [feature, int multiplier ds, RMS of the constraint over its boundary] at the current state."""
    row = solver.constraint_values(name)
    return {'kind': 'table', 'columns': ['feature', *CONSTRAINT_COLUMNS], 'units': ['', '', ''],
            'rows': [[name, *row]], 'time': solver.time, **dict(zip(CONSTRAINT_COLUMNS, row))}


def _issue(vctx, physics_spec, feature_spec, error) -> list:
    return [Issue('error', feature_path(physics_spec, feature_spec), error_message(error))]


def _validate_general(vctx, physics_spec, feature_spec, values):
    issues, n_variables = _equation_issues(vctx, physics_spec, feature_spec, values)
    if issues:
        return issues
    dimension = _dimension(vctx)
    try:
        terms = compile_general(_general_texts(values), values['equation'] - 1, n_variables, dimension)
        check_names(terms, domain_names(vctx.parameters, n_variables, dimension),
                    f'a general form may use {DOMAIN_NAMES_TEXT.split(" and test(")[0]}', n_variables)
    except ExpressionError as error:
        return _issue(vctx, physics_spec, feature_spec, error)
    return []


def _validate_weak(vctx, physics_spec, feature_spec, values, boundary=False):
    n_variables = _settings(vctx, physics_spec).get('n_variables', 1)
    dimension = _dimension(vctx)
    try:
        terms = compile_weak(values['weak'], n_variables, dimension, boundary)
        if boundary:
            check_names(terms, boundary_names(vctx.parameters, n_variables, dimension),
                        f'a weak boundary term may use {BOUNDARY_NAMES_TEXT}', n_variables)
        else:
            check_names(terms, domain_names(vctx.parameters, n_variables, dimension),
                        f'a weak contribution may use {DOMAIN_NAMES_TEXT}', n_variables)
    except ExpressionError as error:
        return _issue(vctx, physics_spec, feature_spec, error)
    return []


def _validate_weak_boundary(vctx, physics_spec, feature_spec, values):
    return _validate_weak(vctx, physics_spec, feature_spec, values, boundary=True)


def _validate_constraint(vctx, physics_spec, feature_spec, values):
    n_variables = _settings(vctx, physics_spec).get('n_variables', 1)
    multiplier = VARIABLE_NAMES.index(values['multiplier'])
    if multiplier >= n_variables:
        return [Issue('error', feature_path(physics_spec, feature_spec),
                      f"multiplier '{values['multiplier']}' but the physics has n_variables = {n_variables} (declare "
                      'one more variable for the multiplier)')]
    dimension = _dimension(vctx)
    try:
        terms, _ = compile_constraint(values['constraint'], multiplier, n_variables, dimension)
        check_names(terms, boundary_names(vctx.parameters, n_variables, dimension, rates=False),
                    f'a constraint may use {VALUE_NAMES_TEXT}', n_variables)
    except ExpressionError as error:
        return _issue(vctx, physics_spec, feature_spec, error)
    return []


_GENERAL_HELP = {
    'flux_x': 'Flux Gamma, x component (the conservative flux of div(Gamma); -c ux for diffusion).',
    'flux_y': 'Flux Gamma, y component (-c uy for diffusion).',
    'flux_z': 'Flux Gamma, z component (3D only; -c uz for diffusion).',
    'source': 'Source F of e_a u_tt + d_a u_t + div(Gamma) = F.',
    'd_a': 'Coefficient of the first time derivative of the equation\'s variable.',
    'e_a': 'Coefficient of the second time derivative of the equation\'s variable.'}
_GENERAL_TIPS = {
    'flux_x': 'Flux of the equation along x; empty means zero.', 'flux_y': 'Flux along y; empty means zero.',
    'flux_z': 'Flux along z (3D models only); empty means zero.', 'source': 'Source term; empty means zero.',
    'd_a': 'Factor of the first time derivative (diffusion-like time dependence); empty means zero.',
    'e_a': 'Factor of the second time derivative (wave-like time dependence); empty means zero.'}
_GENERAL_PARAMS = (_EQUATION_PARAM,) + tuple(
    Param(key, 'str', '0' if key == 'source' else '', label=key,
          help=f'{_GENERAL_HELP[key]} Expression of {DOMAIN_NAMES_TEXT.split(" and test(")[0]}; empty = 0.',
          tip=_GENERAL_TIPS[key])
    for key in GENERAL_TEXTS)

_WEAK_HELP = (
    'Weak expression W of 0 = integral of W over the selected domains (summed over every weak_contribution): every '
    'term carries exactly one test function, test(u), test(ux), ... or dot(..., grad(test(u))); grad(u) is the '
    'vector (ux, uy[, uz]), dot(a, b) the product of two such vectors. Example, -div(c grad u) = f: '
    '-c*dot(grad(u), grad(test(u))) + f*test(u); time terms: -ut*test(u) (first order), -utt*test(u) (second). '
    'Gradients with a kink at the solution (abs, sqrt or a fractional power of ux**2 + uy**2) need regularising, e.g. '
    '(1e-12 + ux**2 + uy**2)**((p - 2)/2), or the exact Jacobian is infinite there.')
_FLUX_FEATURE = replace(
    _SHARED['flux'],
    params=(_EQUATION_PARAM,
            Param('g', 'str', '0', label='Boundary flux g', help='Inward flux g of -n . Gamma = g - q u.',
                  tip='Flux into the domain through the boundary.'),
            Param('q', 'str', '0', label='Boundary absorption q',
                  help='Robin coefficient q of g - q u (q > 0 anchors the solution like a Dirichlet boundary).',
                  tip='Coefficient of the unknown in the boundary flux (a Robin condition).')),
    description='-n . Gamma = g - q u on the selected boundaries (n out of the domain, Gamma the flux of the general '
                'form); g and q may use parameters, x, y (z), t and the dependent variables (exact derivatives). On '
                'an interior outline: a line source g - q u.')

_GENERAL_FEATURES = (
    FeatureType(_GENERAL_FEATURE, 'General form equation', 'domain_condition', 'domain', params=_GENERAL_PARAMS,
                summary='Sets the flux, source and time terms of one equation on the selected domains.',
                description='e_a u_tt + d_a u_t + div(Gamma) = F for equation `equation` on the selected domains: '
                            'Gamma = (flux_x, flux_y[, flux_z]), F = source, expressions (empty = 0). The solved domain '
                            'is the union of every general_form feature; later features replace earlier ones of the '
                            'same equation where they overlap. Newton takes the exact derivatives of the '
                            'expressions.',
                apply=_apply_general, validate=_validate_general, grids=_GRIDS),
    _SHARED['dirichlet'], _FLUX_FEATURE, _SHARED['initial_values'], _SHARED['pde_probe'],
    _SHARED['eigenvalue_table'],
)

_WEAK_FEATURES = (
    FeatureType(_WEAK_FEATURE, 'Weak contribution', 'domain_condition', 'domain',
                params=(Param('weak', 'str', '-dot(grad(u), grad(test(u)))', label='Weak expression',
                              help=f'{_WEAK_HELP} May use {DOMAIN_NAMES_TEXT}.',
                              tip='The equation in weak form: every term is multiplied by a test function.'),),
                summary='Adds an equation written in weak form on the selected domains.',
                description='Adds W to 0 = integral of W over the selected domains; contributions add up. The '
                            'solved domain is the union of every weak contribution; every dependent variable but a '
                            'constraint multiplier needs a term with its test function on all of it. Newton takes '
                            'the exact derivatives of W.',
                apply=_apply_weak, validate=_validate_weak, grids=_GRIDS),
    FeatureType(_BOUNDARY_FEATURE, 'Weak boundary term', 'boundary_condition', 'boundary',
                params=(Param('weak', 'str', '-u*test(u)', label='Weak expression',
                              help='Boundary weak expression added to 0 = integral of W: g*test(u) prescribes the '
                                   'outward flux n . (c grad u) = g of a -c*dot(grad(u), grad(test(u))) domain term, '
                                   f'-h*(u - T)*test(u) a Robin condition (the default: h = 1, T = 0). May use '
                                   f'{BOUNDARY_NAMES_TEXT}.',
                              tip='A boundary term in weak form, multiplied by a test function.'),),
                summary='Adds a boundary term written in weak form on the selected boundaries.',
                description='Adds the integral of W over the selected outer faces and object outlines (interior '
                            'outlines: a line source); no gradients or normals on boundaries.',
                apply=_apply_weak_boundary, validate=_validate_weak_boundary, grids=_GRIDS),
    FeatureType(_CONSTRAINT_FEATURE, 'Weak constraint', 'boundary_condition', 'boundary', result_kind='table',
                params=(Param('multiplier', 'choice', 'v', label='Multiplier', choices=VARIABLE_NAMES,
                              help='Dependent variable that carries the Lagrange multiplier (declare it in '
                                   'n_variables; it has no domain terms and lives on the constraint boundary only). '
                                   'For a -c*dot(grad(u), grad(test(u))) domain term it equals the outward flux '
                                   'n . (c grad u) needed to hold the constraint.',
                              tip='Which extra unknown holds the force or flux that enforces the constraint.'),
                        Param('constraint', 'str', 'u', label='Constraint',
                              help=f'R of the constraint R = 0 on the boundary: expression of {VALUE_NAMES_TEXT} '
                                   '(e.g. u - 1, or u - v_ref*x).',
                              tip='The expression that is held at zero on the selected boundaries.')),
                summary='Holds an expression of the unknowns at zero on the selected boundaries with an extra '
                        'unknown (a Lagrange multiplier).',
                description='R = 0 on the selected boundaries, weakly: adds lam * sum_l dR/du_l test(u_l) + test(lam) '
                            'R to the boundary weak form, lam = the multiplier variable on the boundary dofs (where a '
                            'constrained variable is not Dirichlet-fixed). The system is symmetric indefinite: not on '
                            "the cudss back end, no eigenfrequency study. Result table: multiplier_integral (integral "
                            'of lam over the boundary) and constraint_rms (RMS of R).',
                apply=_apply_constraint, result=_constraint_result, validate=_validate_constraint, grids=_GRIDS),
    _SHARED['dirichlet'], _SHARED['initial_values'], _SHARED['pde_probe'], _SHARED['eigenvalue_table'],
)


# ---- validation (CPU only) ----
def _enabled(physics_spec, feature_types):
    """(FeatureSpec, FeatureType) of the enabled features whose type is one of feature_types {name: FeatureType}."""
    for feature in physics_spec.features:
        if feature.enabled and feature.type in feature_types:
            yield feature, feature_types[feature.type]


def _make_validate(type_name):
    def validate(vctx, physics_spec, settings_values):
        """Mesh kind, name clashes, a test-function term per variable, multipliers, the time / eigen terms the study
        needs and the back end of a constrained system."""
        issues = held_flux_issues(vctx, physics_spec)
        path = ('physics', physics_spec.name)
        mesh_spec = vctx.spec.find_mesh(physics_spec)
        if mesh_spec is not None and mesh_spec.kind not in _GRIDS:
            issues.append(Issue('error', path, f"{type_name} needs a triangle (2D) or tetrahedron (3D) mesh; mesh "
                                               f"'{mesh_spec.name}' is a {mesh_spec.kind} mesh (set its kind to "
                                               "'triangles' / 'tetrahedra')"))
        n_variables = settings_values.get('n_variables', 1)
        dimension = _dimension(vctx)
        variables = VARIABLE_NAMES[:n_variables]
        clashes = sorted((reserved_names(n_variables, dimension) & set(vctx.parameters))
                         | {name for name in vctx.parameters if name.startswith(TEST_PREFIX)})
        if clashes:
            issues.append(Issue('error', path, f"parameters {', '.join(clashes)} clash with the {type_name} names of "
                                               'the dependent variables, their rates, the test functions or the '
                                               'coupled sources: rename them'))
        features = {feature.name: feature for feature in (_GENERAL_FEATURES if type_name == GENERAL_TYPE_NAME
                                                          else _WEAK_FEATURES)}
        domain_terms, boundary_terms, constraints, dirichlet = [], [], [], set()
        for feature, feature_type in _enabled(physics_spec, features):
            values = vctx.values(feature_type.params, feature.params)
            if values is None:
                continue
            try:   # a failing compile is reported by the feature's own validation
                if feature.type == _GENERAL_FEATURE and values['equation'] <= n_variables:
                    domain_terms.append(compile_general(_general_texts(values), values['equation'] - 1, n_variables,
                                                        dimension))
                elif feature.type == _WEAK_FEATURE:
                    domain_terms.append(compile_weak(values['weak'], n_variables, dimension))
                elif feature.type == _BOUNDARY_FEATURE:
                    boundary_terms.append(compile_weak(values['weak'], n_variables, dimension, True))
                elif feature.type == _CONSTRAINT_FEATURE and VARIABLE_NAMES.index(values['multiplier']) < n_variables:
                    multiplier = VARIABLE_NAMES.index(values['multiplier'])
                    terms, constrained = compile_constraint(values['constraint'], multiplier, n_variables, dimension)
                    constraints.append((feature, multiplier, terms, constrained))
                elif feature.type == 'dirichlet':
                    dirichlet.add(values['equation'] - 1)
            except ExpressionError:
                continue
        multipliers = {multiplier for _, multiplier, _, _ in constraints}
        domain_feature = _GENERAL_FEATURE if type_name == GENERAL_TYPE_NAME else _WEAK_FEATURE
        for index, variable in enumerate(variables):
            if index in multipliers:
                if any(index in terms.rows or terms.reads(variable, dimension) for terms in domain_terms):
                    issues.append(Issue('error', path, f"'{variable}' is the multiplier of a weak constraint and "
                                                       f'may not appear in a {domain_feature} feature'))
                if index in dirichlet:
                    issues.append(Issue('error', path, f"'{variable}' is the multiplier of a weak constraint and "
                                                       'cannot have a Dirichlet boundary'))
            elif domain_terms and not any(index in terms.rows for terms in domain_terms):
                issues.append(Issue('error', path, f"no enabled '{domain_feature}' feature has a term with the test "
                                                   f"function of '{variable}' (test({variable}), "
                                                   f"test({variable}x), ...): every dependent variable needs one, "
                                                   'unless it is the multiplier of a weak constraint'))
        if not domain_terms:
            issues.append(Issue('error', path, f"no enabled '{domain_feature}' feature: add one on the domains to "
                                               'solve'))
        for position, (feature, multiplier, _, constrained) in enumerate(constraints):
            if set(constrained) & multipliers:
                issues.append(Issue('error', path, f"weak constraint '{feature.name}' constrains the multiplier of "
                                                   'another constraint'))
            for other, other_multiplier, _, _ in constraints[position + 1:]:
                if other_multiplier == multiplier and set(other.selection) & set(feature.selection):
                    issues.append(Issue('error', path, f"weak constraints '{feature.name}' and '{other.name}' share "
                                                       f"boundaries and the multiplier '{variables[multiplier]}': "
                                                       'give each its own multiplier'))
        for terms in boundary_terms:
            used = [variables[index] for index in multipliers
                    if index in terms.rows or terms.reads(variables[index], dimension)]
            if used:
                issues.append(Issue('error', path, f"a weak boundary term uses '{used[0]}', the multiplier of a "
                                                   'weak constraint'))
        names = set()
        for terms in (*domain_terms, *boundary_terms):
            names |= terms.names
        first, second = time_derivative_names(n_variables), second_rate_names(n_variables)
        orders = {index: (2 if second[index] in names else (1 if first[index] in names else 0))
                  for index in range(n_variables) if index not in multipliers}
        if vctx.study_type == EIGENFREQUENCY_STUDY:
            if constraints:
                issues.append(Issue('error', path, 'an eigenfrequency (eigenvalue) study cannot take weak '
                                                   'constraints (the multiplier has no mass): use Dirichlet '
                                                   'boundaries'))
            missing = [variables[index] for index, order in orders.items() if order == 0]
            if domain_terms and missing:
                issues.append(Issue('error', path, 'an eigenfrequency (eigenvalue) study needs a time-derivative '
                                                   f"term of every variable (the mass matrix M); '{missing[0]}' has "
                                                   'none'))
            if any(first[index] in names for index in range(n_variables)) and any(
                    second[index] in names for index in range(n_variables)):
                issues.append(Issue('error', path, 'an eigenfrequency (eigenvalue) study takes first or second '
                                                   'time-derivative terms, not both (a damped or mixed-order '
                                                   'system is a quadratic eigenvalue problem)'))
        if (vctx.study_type == TIME_DEPENDENT_STUDY and settings_values.get('time_mode') == 'transient'
                and domain_terms and not any(orders.values())):
            issues.append(Issue('warning', path, 'time_mode transient but no time-derivative term: every step solves '
                                                 'the stationary problem'))
        if constraints:
            resolved = (vctx.solvers(physics_spec) or {}).get('linear')
            back_end = resolved.values.get('back_end') if resolved is not None else None
            if back_end in CUDSS_BACK_ENDS:
                issues.append(Issue('error', path, f"weak constraints give a saddle-point system the '{back_end}' "
                                                   "back end does not pivot: choose another 'linear' back end"))
        return issues
    return validate


# ---- types ----
def _make_create(type_name):
    def create(ctx, physics_spec, values):
        if ctx.domain.grid_kind not in _GRIDS:
            raise ValueError(f"{type_name} '{physics_spec.name}' needs a triangles or tetrahedra mesh")
        runtimes = ctx.solvers(physics_spec.name)
        transient = values['time_mode'] == 'transient'
        return FormPDEPhysics(
            ctx.domain, values['n_variables'], element_order(values), type_name=type_name,
            time_mode=values['time_mode'], time_step=values['time_step'] if transient else math.inf,
            time_scheme=values['time_scheme'], tolerance=values['tolerance'],
            max_iterations=values['max_iterations'], damping=values['damping'], eigen_shift=values['eigen_shift'],
            parameters=ctx.parameters, linear_solver=runtimes.get('linear'), eigen_solver=runtimes.get('eigen'))
    return create


_COMMON_DESCRIPTION = (
    'Newton takes the exact Jacobian of the expressions (symbolic differentiation; no Picard): a problem whose '
    'Jacobian reads no solution name is linear and solves in one step with a kept factor. Lagrange P1 / P2 on '
    'triangles (isoparametric P2 on curved edges) and tetrahedra (straight elements); time: BDF1 / BDF2 (first '
    'time derivatives) and Newmark average acceleration (second ones; initial acceleration from the equation); '
    'eigenfrequency study: K x = lambda M x nearest eigen_shift, M from the second time-derivative terms (lambda = '
    'omega^2) or else the first ones (refused with both kinds, a variable without one, or a weak constraint). '
    'Fields: u (nodal) and per element ux, uy (uz) and ut, likewise v and w, plus the coupled slots coupled_1..3 '
    "(readable in the expressions; written by a coupling such as field_transfer). A moving_mesh coupling "
    '(moving_mesh_deformation) re-assembles it on the deformed mesh (ALE: in a transient run every ut a domain term '
    'reads is the rate at a fixed point ut - w . grad u, w the mesh velocity, first order in time; utt terms refuse a '
    'moving mesh, boundary terms reading a rate a boundary that moves). Not here: Picard iterations, gradients or '
    'normals in boundary expressions, global (integral) constraints, mixed time derivatives (uxt), tensor '
    '(rectangular-cell) meshes.')

GENERAL_FORM_PDE = PhysicsType(
    name=GENERAL_TYPE_NAME,
    label='General form PDE',
    default_instance_name='pde',
    description=('Equation-based modelling (general form): for each of n_variables dependent variables u, v, w solve '
                 'e_a u_tt + d_a u_t + div(Gamma) = F with the flux Gamma, the source F and d_a, e_a written as '
                 f'expressions of {DOMAIN_NAMES_TEXT.split(" and test(")[0]} (general_form feature per equation and '
                 'domain; later features of an equation replace earlier ones where they overlap). Boundaries: '
                 'Dirichlet u = value, flux -n . Gamma = g - q u (g, q may use the dependent variables), the rest '
                 'zero flux; object outlines inside the solved domain act as interior boundaries. '
                 + _COMMON_DESCRIPTION),
    summary='Solves a partial differential equation you write yourself as a conservation law: a flux, a source and '
            'time terms, each an expression.',
    settings=_GENERAL_SETTINGS,
    features=_GENERAL_FEATURES,
    state_fields=tuple(ALL_FIELD_INFOS.values()),
    output_fields=tuple(ALL_FIELD_INFOS.values()),
    source_slots={slot: ('', f"value per element readable as '{slot}' in the expressions") for slot in COUPLED_SLOTS},
    supported_studies=(STATIONARY_STUDY, TIME_DEPENDENT_STUDY, EIGENFREQUENCY_STUDY),
    default_study={'type': STATIONARY_STUDY},
    create=_make_create(GENERAL_TYPE_NAME),
    validate=_make_validate(GENERAL_TYPE_NAME),
    memory_estimate=_memory_estimate,
    time_estimate=pde_time_estimate,
    steps_in_time=lambda settings_values: settings_values.get('time_mode') == 'transient',
    dimensions=(2, 3),
    solver_roles={'linear': PDE_LINEAR_ROLE, 'eigen': eigen_role((EIGENFREQUENCY_STUDY,))},
    backends=('gpu', 'cpu'),   # host numpy assembly and factor; state arrays on the Domain's xp
    grids=_GRIDS,
)

WEAK_FORM_PDE = PhysicsType(
    name=WEAK_TYPE_NAME,
    label='Weak form PDE',
    default_instance_name='pde',
    description=('Equation-based modelling (weak form): 0 = integral of W over the solved domain plus boundary '
                 'integrals, W written with test functions (e.g. -c*dot(grad(u), grad(test(u))) + f*test(u) - '
                 'ut*test(u) for u_t - div(c grad u) = f) as expressions of ' + DOMAIN_NAMES_TEXT + '. Features: '
                 'weak_contribution (domains; contributions add), weak_boundary (boundary terms of the values and '
                 'first rates), weak_constraint (R(u) = 0 on boundaries by a Lagrange multiplier, one of the declared '
                 f'variables), Dirichlet u = value; a boundary without terms has zero natural flux. Up to '
                 f'{MAX_VARIABLES} variables (multipliers included). ' + _COMMON_DESCRIPTION),
    summary='Solves a partial differential equation you write yourself in weak form, with test functions, as in a '
            'finite element textbook.',
    settings=_WEAK_SETTINGS,
    features=_WEAK_FEATURES,
    state_fields=tuple(ALL_FIELD_INFOS.values()),
    output_fields=tuple(ALL_FIELD_INFOS.values()),
    source_slots={slot: ('', f"value per element readable as '{slot}' in the expressions") for slot in COUPLED_SLOTS},
    supported_studies=(STATIONARY_STUDY, TIME_DEPENDENT_STUDY, EIGENFREQUENCY_STUDY),
    default_study={'type': STATIONARY_STUDY},
    create=_make_create(WEAK_TYPE_NAME),
    validate=_make_validate(WEAK_TYPE_NAME),
    memory_estimate=_memory_estimate,
    time_estimate=pde_time_estimate,
    steps_in_time=lambda settings_values: settings_values.get('time_mode') == 'transient',
    dimensions=(2, 3),
    solver_roles={'linear': PDE_LINEAR_ROLE, 'eigen': eigen_role((EIGENFREQUENCY_STUDY,))},
    backends=('gpu', 'cpu'),
    grids=_GRIDS,
)


def _selftest_cases():
    from .selftests_forms import SELFTEST_CASES
    return SELFTEST_CASES


def register(registry):
    """The general_form_pde and weak_form_pde types, the 'pde_weak_poisson_square' template and the selftest
    loader."""
    registry.register_physics(GENERAL_FORM_PDE)
    registry.register_physics(WEAK_FORM_PDE)
    registry.register_template(
        'pde_weak_poisson_square', WEAK_TEMPLATE_LABEL, WEAK_TEMPLATE_DESCRIPTION, weak_template_spec,
        summary='A Poisson equation written in weak form with test functions on a unit square with u = 0 on the '
                'edges: the starting point for weak-form models.')
    registry.register_selftests(_selftest_cases)
