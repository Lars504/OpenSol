"""Run-time recipe of the PDE types (coefficient_form_pde, general_form_pde, weak_form_pde): the host numpy assemblies,
the 'linear' / 'eigen' solver work and the published element state, counted from solver.py and
fem/coefficient_pde.py."""
import math
from dataclasses import dataclass

from ...core import time_estimate as te
from ...core.constants import TETRAHEDRON_MESH
from ...core.memory_estimate import FLOAT32_BYTES, FLOAT64_BYTES
from ...fem.diffusion import FEM_FILL_FACTOR, lagrange_entries_per_dof
from ...fem.diffusion3d import FEM_FILL_FACTOR_3D
from ...model.definition_helpers import (coupling_target, eigen_factorization, eigen_search_counts, element_order,
                                         linear_solver_cudss, numpy_calls)
from ...model.expressions import compile_expression
from ...model.geometry import resolve_geometry
from ...model.schema import EIGENFREQUENCY_STUDY, resolve_values
from .coefficients import (ALL_COEFFICIENTS, COUPLED_SLOTS, MATRIX_COEFFICIENTS, VARIABLE_NAMES, compile_coefficients,
                           is_unset, is_zero, solution_names, time_derivative_names)
from .forms import GENERAL_TEXTS, compile_constraint, compile_flux, compile_general, compile_weak, second_rate_names

MESH_DEFORMATION_COUPLING = 'moving_mesh_deformation'   # coupling/definitions_ale.DEFORMATION_COUPLING
RESIDUAL_ITEM = 'residual assembly'
JACOBIAN_ITEM = 'Jacobian assembly'
GEOMETRY_ITEM = 'element geometry of the moved mesh'
INITIAL_ACCELERATION_ITEM = 'initial acceleration (mass matrix and residual)'
PENCIL_ITEM = 'stiffness and mass matrices'
STATE_ITEM = 'element state'

# Newton / Picard iterations of one nonlinear solve: quadratic convergence from the last state to the default 1e-8
NEWTON_ITERATIONS_GUESS = 5
# host bytes counted from the code (numpy, float64): one multiply-add of an einsum reads two values and updates one
_CONTRACTION_BYTES = 3 * FLOAT64_BYTES
_POINT_ARRAYS = 30             # values per rule point and field: coefficients, their finite check, F_k and S_k products
_GEOMETRY_VALUES = 42          # values per rule point: positions, Jacobian, determinant, inverse, weights
_VECTOR_SCATTER_BYTES = 40     # per element unknown: global id, weight and bincount of the residual
_PATTERN_ADD_BYTES = 28        # per block entry: value, int32 slot, read and write of the pattern slot
_PATTERN_REDUCE_BYTES = 24     # per stored entry: take index, value read and written
_RESIDUAL_CHUNK_CALLS, _JACOBIAN_CHUNK_CALLS, _GEOMETRY_CHUNK_CALLS, _STATE_CHUNK_CALLS = 80, 60, 40, 30


@dataclass(frozen=True)
class _Equations:
    """What the features say about the problem: entities of the solved domain, the names every term reads, those the
    Jacobian reads, whether it is nonlinear, the highest time orders present."""
    entities: tuple
    names: frozenset
    matrix_names: frozenset
    nonlinear: bool
    first_order: bool
    second_order: bool


def _equations(context, n_variables, dimension) -> _Equations:
    """_Equations of the enabled features (compiled as the solver does in _compile_domain / _classify)."""
    physics_type = context.registry.physics_type(context.physics_spec.type)
    entities, names, matrix_names, time_names = [], set(), set(), set()
    first_rates, second_rates = set(time_derivative_names(n_variables)), set(second_rate_names(n_variables))
    coefficient_form = False
    for feature in context.physics_spec.features:
        if not feature.enabled:
            continue
        values = resolve_values(physics_type.feature_type(feature.type).params, feature.params, context.parameters)
        terms = None
        if feature.type == 'coefficients':
            coefficient_form = True
            entities += list(feature.selection)
            texts = {name: values[name] for name in ALL_COEFFICIENTS if not is_unset(values[name])}
            for name, expression in compile_coefficients(feature.name, 0, (), texts, dimension).expressions.items():
                names |= expression.names
                time_names |= {name} & {'d_a', 'e_a'}
                if name in MATRIX_COEFFICIENTS:
                    matrix_names |= expression.names
        elif feature.type == 'general_form':
            entities += list(feature.selection)
            terms = compile_general({key: values[key] for key in GENERAL_TEXTS}, values['equation'] - 1, n_variables,
                                    dimension)
        elif feature.type in ('weak_contribution', 'weak_boundary'):
            boundary = feature.type == 'weak_boundary'
            if not boundary:
                entities += list(feature.selection)
            terms = compile_weak(values['weak'], n_variables, dimension, boundary)
        elif feature.type == 'weak_constraint':
            terms, _ = compile_constraint(values['constraint'], VARIABLE_NAMES.index(values['multiplier']),
                                          n_variables, dimension)
        elif feature.type == 'flux' and physics_type.name == 'coefficient_form_pde':
            for key in ('g', 'q'):
                if not is_zero(values[key]):
                    found = compile_expression(str(values[key])).names
                    names |= found
                    matrix_names |= found if key == 'q' else set()
        elif feature.type == 'flux':
            terms = compile_flux(values['g'], values['q'], values['equation'] - 1, n_variables, dimension)
        elif feature.type == 'dirichlet':
            names |= compile_expression(str(values['value'])).names & {'t'}
        if terms is not None:
            names |= terms.names
            matrix_names |= terms.jacobian_names
    solution = set(solution_names(n_variables, dimension)) | first_rates | second_rates
    return _Equations(tuple(dict.fromkeys(entities)), frozenset(names), frozenset(matrix_names),
                      nonlinear=bool((names if coefficient_form else matrix_names) & solution),
                      first_order=bool('d_a' in time_names or names & first_rates),
                      second_order=bool('e_a' in time_names or names & second_rates))


def _rule_points(tetrahedral, order) -> int:
    """Points of CoefficientSpace's element rule."""
    if tetrahedral:
        from ...fem.quadrature3d import tetrahedron_rule
        return len(tetrahedron_rule(2 * order + 1).weights)
    from ...fem.quadrature import triangle_rule
    return len(triangle_rule(min(2 * order + 2, 6)).weights)


def pde_time_estimate(settings_values, mesh, context):
    """Per Newton iteration (one for a linear problem) a residual assembly and a back substitution; Jacobian and factor
    per iteration when nonlinear, per solve when the geometry, t or a coupled source changes the matrix, else kept
    (BDF2: the BDF1 start has its own); per solve the element state. Eigenfrequency: K, M and the 'eigen' solves."""
    from ...fem.coefficient_pde import CHUNK_ELEMENTS
    tetrahedral = mesh.kind == TETRAHEDRON_MESH
    dimension = 3 if tetrahedral else 2
    order = element_order(settings_values)
    count = int(settings_values.get('n_variables', 1))
    equations = _equations(context, count, dimension)
    shapes = resolve_geometry(context.spec, context.parameters, errors={})
    elements = float(min(context.selection_cells(equations.entities, shapes), int(mesh.n_elements)))
    solved_share = elements / max(int(mesh.n_elements), 1)
    dofs = solved_share * (int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0))
    unknowns = max(count * dofs, 1.0)
    entries = lagrange_entries_per_dof(mesh, order) * dofs * count ** 2
    local = {(2, 1): 3, (2, 2): 6, (3, 1): 4, (3, 2): 10}[(dimension, order)]
    points = elements * _rule_points(tetrahedral, order)
    chunks = math.ceil(elements / CHUNK_ELEMENTS)

    transient = context.time_dependent and settings_values.get('time_mode') == 'transient'
    basis_products = local * count * (1 + dimension)   # multiply-adds per rule point of a value and gradient
    residual_ops = (te.HostStream(
        points * (_CONTRACTION_BYTES * (2 * basis_products + (2 * local * count if transient else 0))
                  + FLOAT64_BYTES * _POINT_ARRAYS * count) + _VECTOR_SCATTER_BYTES * local * count * elements),
        numpy_calls(_RESIDUAL_CHUNK_CALLS * chunks))
    derivative_values = (count * (1 + dimension)) ** 2   # dF / dS by value and gradient, zeroed, filled and read
    block_products = count ** 2 * (local * dimension ** 2 + local ** 2 * dimension
                                   + 2 * (local * dimension + local ** 2) + local + local ** 2)
    jacobian_ops = (te.HostStream(
        points * (_CONTRACTION_BYTES * block_products + 3 * FLOAT64_BYTES * derivative_values)
        + _PATTERN_ADD_BYTES * (local * count) ** 2 * elements + _PATTERN_REDUCE_BYTES * entries),
        numpy_calls(_JACOBIAN_CHUNK_CALLS * chunks))
    geometry_ops = (te.HostStream(points * (FLOAT64_BYTES * _GEOMETRY_VALUES
                                            + _CONTRACTION_BYTES * local * dimension ** 2)),
                    numpy_calls(_GEOMETRY_CHUNK_CALLS * chunks))
    state_fields = count * (2 + dimension)   # u, grad u, ut per variable
    state_ops = (te.HostStream(points * _CONTRACTION_BYTES * (basis_products + local * count + state_fields)
                               + 2 * FLOAT64_BYTES * state_fields * float(mesh.n_elements)),
                 te.Transfer(FLOAT32_BYTES * state_fields * float(mesh.n_elements)),
                 numpy_calls(_STATE_CHUNK_CALLS * chunks))
    fill = FEM_FILL_FACTOR_3D[order] if tetrahedral else FEM_FILL_FACTOR
    system = dict(unknowns=unknowns, nnz=entries, value_bytes=FLOAT64_BYTES, dimensions=dimension, plan_reused=True,
                  factor_scale=fill, solve_scale=fill)

    if context.study.type == EIGENFREQUENCY_STUDY:
        from ...solvers.arpack_shift_invert import CUDSS_FACTORIZATIONS, LANCZOS_APPLICATIONS_PER_BASIS
        host = {} if eigen_factorization(context.solvers) in CUDSS_FACTORIZATIONS else {'backend': 'cpu'}
        shift_work, resonances = eigen_search_counts(context)
        items = (te.TimeItem(RESIDUAL_ITEM, 'assembly', 1.0, 'exact', residual_ops),
                 te.TimeItem(PENCIL_ITEM, 'assembly', 2.0, 'exact', jacobian_ops),
                 te.TimeItem(STATE_ITEM, 'resonance', resonances, 'bounded', state_ops))
        return te.combine((te.TimeEstimate(items), context.solver_work(
            'eigen', eigenpairs=int(context.count('eigenpairs', 1) or 1),
            applications_per_basis=LANCZOS_APPLICATIONS_PER_BASIS, **system, **shift_work, **host)))

    moving = any(coupling.enabled and coupling.target == context.name and coupling.type == MESH_DEFORMATION_COUPLING
                 for coupling in context.spec.couplings)
    driven = coupling_target(context)
    solves_limit, per_step = None, True
    if transient:
        solves, kind = 1.0, 'exact'
    elif context.time_dependent and (driven or 't' in equations.names):   # re-solved only after an input changed
        solves, kind = 1.0, 'bounded'
    else:
        solves, kind, solves_limit = context.static_solves() if driven else (1.0, 'exact', None)
        per_step = False
    iterations, iterations_kind, limit = solves, kind, solves_limit
    if equations.nonlinear:
        limit = (solves_limit or solves) * int(settings_values.get('max_iterations') or 25)
        iterations, iterations_kind = min(solves * NEWTON_ITERATIONS_GUESS, limit), 'guess'
    matrix_follows_time = 't' in equations.matrix_names and per_step
    matrix_follows_source = bool(equations.matrix_names & set(COUPLED_SLOTS)) and driven
    if equations.nonlinear or moving or matrix_follows_time or matrix_follows_source:
        jacobians, jacobians_kind, jacobians_limit, jacobians_per_step = iterations, iterations_kind, limit, per_step
    else:
        bdf_restart = transient and equations.first_order and settings_values.get('time_scheme') == 'bdf2'
        jacobians = 2.0 if bdf_restart else 1.0
        jacobians_kind, jacobians_limit, jacobians_per_step = 'exact', None, False

    def counter(name):
        return ('solvers', context.name, 'counters', name)

    on_cudss = linear_solver_cudss(context.solvers)
    if on_cudss:   # the solver work of a factor refreshed from device values books no upload of the host Jacobian
        jacobian_ops += (te.Transfer(FLOAT64_BYTES * entries),)
    items = [te.TimeItem(RESIDUAL_ITEM, 'iteration', iterations, iterations_kind, residual_ops, limit=limit,
                         per_step=per_step, counter=counter('residual_assemblies')),
             te.TimeItem(JACOBIAN_ITEM, 'assembly', jacobians, jacobians_kind, jacobian_ops,
                         limit=jacobians_limit, per_step=jacobians_per_step, counter=counter('jacobian_assemblies')),
             te.TimeItem(STATE_ITEM, 'solve', solves, kind, state_ops, limit=solves_limit, per_step=per_step)]
    if moving:   # a new view per displacement (the reference geometry is computed at build)
        items.append(te.TimeItem(GEOMETRY_ITEM, 'solve', solves, kind, geometry_ops, limit=solves_limit,
                                 per_step=per_step))
    factorizations = jacobians
    if transient and equations.second_order:   # Newmark start: M a_0 = -R(u_0) on its own factor
        items.append(te.TimeItem(INITIAL_ACCELERATION_ITEM, 'setup', 1.0, 'exact', residual_ops + jacobian_ops))
        if not jacobians_per_step:   # next to one factor per step it is left out
            factorizations += 1.0
    host = {} if on_cudss else {'backend': 'cpu'}
    linear = context.solver_work(
        'linear', solves=iterations, solves_kind=iterations_kind, per_step=per_step, factorizations=factorizations,
        factorizations_kind=jacobians_kind, factorizations_per_step=jacobians_per_step, device_values=True,
        **system, **host)
    dt_limit = float(settings_values.get('time_step') or math.inf) if transient else math.inf
    return te.combine((te.TimeEstimate(tuple(items), dt_limit=dt_limit), linear))
