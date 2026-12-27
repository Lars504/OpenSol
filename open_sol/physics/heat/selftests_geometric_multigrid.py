"""Self-tests of the pcg 'geometric_multigrid' preconditioner (solvers.geometric_multigrid): the cycle, the merged-cell
operator, solves and refusals on synthetic 5 / 7-point window operators (cpu), the gpu kernels against their numpy
twins, and a heated 3D layer stack on a graded mesh against host SuperLU (the 2D graded dot with a 100x contrast is
selftests_multigrid's); specs fresh."""
import functools

import numpy as np

from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import (EXACT_CG_TOLERANCE, SubChecks, norm_relative_error, skip_result, solver_role,
                                       with_exact_cg)
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           RefinementSpec, SolverDefaultsSpec, SolverSpec, StudySpec)
from .selftests_multigrid import HEAT_TYPE_NAME, PHYSICS_NAME, TEMPERATURE_FIELD, _face_laplacian, _heated_dot_spec

GEOMETRIC = 'geometric_multigrid'
SOLUTION_TOLERANCE = 1e-6          # ||x - x_exact|| / ||x_exact||: CG stop 1e-12 x condition number (<~ 1e6)
SYMMETRY_TOLERANCE = 1e-5          # |<y, M x> - <x, M y>| / (their energy norms): float32 round-off of one cycle
COARSE_TOLERANCE = 1e-6            # float32 merged-cell conductances of uniform cells, exact in the formula
# gpu / cpu: float32 round-off (fused multiply-add), and a transfer weight at a rounding tie may land one of its 256
# units apart, which moves single coarse values by <= 1/256
CYCLE_PARITY_TOLERANCE = 1e-4      # one cycle, relative 2-norm over the window
CONDUCTANCE_PARITY_TOLERANCE = 1e-5   # level conductances: no weight enters them
EXCESS_PARITY_TOLERANCE = 1e-3     # level excess, restricted with the weights
PRODUCT_TOLERANCES = {'float64': 1e-13, 'float32': 1e-5}   # matrix-free against the CSR product
# CG iterations to 1e-12 on 256 x 256 uniform cells: ~15-20 with the second-order transfers, some hundreds when the
# coarse levels correct nothing (the smoother alone)
UNIFORM_ITERATIONS = 40

LAYER_RUNS = ('direct', 'geometric_gpu', 'geometric_cpu')   # cpu SuperLU reference, then exact_cg on either backend
LAYER_SIZE, LAYER_HEIGHT = 100e-6, 40e-6   # m
LAYER_CELL, LAYER_FINE_CELL = 5e-6, 1e-6   # m, graded toward the heater
LAYER_FIELD_TOLERANCE = 1e-5       # max |T - T_direct| / rise: float32 T (~3e-5 K steps) over a rise of some 10 K
SINK_TEMPERATURE = 300.0           # K


# --- synthetic window operators ---------------------------------------------------------------------------------------

def _window_operator(lengths, conductivities, wall_axes=(), capacity=0.0, held=None):
    """Host CSR of -div(k grad) on cells of `lengths` (per axis) with every neighbour slot stored, as DiffusionSystem
    assembles it: conductivities per axis (cell arrays or numbers), Dirichlet faces on both ends of wall_axes, capacity
    x cell volume on the diagonal, held cells as identity rows (their couplings stored as 0)."""
    volume = functools.reduce(np.multiply.outer, lengths)
    held = np.zeros(volume.shape, dtype=bool) if held is None else held
    diagonal, conductances = capacity * volume, []
    for axis, conductivity in enumerate(conductivities):
        length = lengths[axis].reshape([-1 if other == axis else 1 for other in range(volume.ndim)])
        half = np.broadcast_to(2.0 * conductivity * volume / length ** 2, volume.shape)
        low, high, first, last = ((slice(None),) * axis + (part,)
                                  for part in (slice(None, -1), slice(1, None), 0, -1))
        conductance = half[low] * half[high] / (half[low] + half[high])
        diagonal[low] += conductance * held[high]
        diagonal[high] += conductance * held[low]
        if axis in wall_axes:
            diagonal[first] += half[first]
            diagonal[last] += half[last]
        conductances.append(np.where(held[low] | held[high], 0.0, conductance))
    diagonal[held] = 1.0
    return _face_laplacian(volume.shape, conductances, diagonal)


def _graded(count, ratio):
    """count cell lengths growing by ratio from the middle outward (the smallest about 1)."""
    return ratio ** np.abs(np.arange(count) - 0.5 * (count - 1) - 0.25)


def _block_conductivity(shape, contrast):
    """1 with a `contrast` x block over the middle quarter to half of every axis (odd edges: pairs straddle them)."""
    conductivity = np.ones(shape)
    conductivity[tuple(slice(count // 4 + 1, count // 2 + 2) for count in shape)] = contrast
    return conductivity


def _window_problems():
    """{name: (host CSR, cell lengths)}: uniform 2D walls; graded 3D with a 100x block, 3 % held cells and z walls;
    2D with k_yy = 1e-3 k_xx and C/dt; a floating (singular) 2D window with a 1e-2 block; a line of cells."""
    rng = np.random.default_rng(23)
    uniform = [np.ones(256), np.ones(256)]
    graded = [_graded(26, 1.2), _graded(21, 1.15), _graded(18, 1.25)]
    shape = tuple(length.size for length in graded)
    anisotropic, floating = [np.ones(160), np.ones(90)], [np.ones(64), np.ones(49)]
    line = [_graded(900, 1.002), np.ones(1)]
    return {
        'uniform_2d': (_window_operator(uniform, (1.0, 1.0), wall_axes=(0, 1)), uniform),
        'graded_contrast_3d': (_window_operator(graded, (_block_conductivity(shape, 100.0),) * 3, wall_axes=(2,),
                                                held=rng.random(shape) < 0.03), graded),
        'anisotropic_2d': (_window_operator(anisotropic, (1.0, 1e-3), capacity=1e-4), anisotropic),
        'floating_2d': (_window_operator(floating, (_block_conductivity((64, 49), 1e-2),) * 2), floating),
        'line_2d': (_window_operator(line, (1.0, 1.0), wall_axes=(0,)), line)}


SINGULAR_PROBLEMS = ('floating_2d',)


def _solver(backend, precision='double'):
    from ...solvers.pcg import PCGSolver
    return PCGSolver(precision=precision, tolerance=EXACT_CG_TOLERANCE, max_iterations=2000, backend=backend,
                     label=lambda: 'geometric multigrid selftest', preconditioner=GEOMETRIC)


def _solution_error(solver, operator, lengths, backend, singular):
    """Relative error of the solve of A x = A x_exact (random x_exact, zero mean when singular) after a factorize with
    captured blocks (gpu)."""
    from ...core.backend import array_module, sparse_module, to_host
    xp = array_module(backend)
    exact = np.random.default_rng(5).random(operator.shape[0]) - 0.5
    if singular:
        exact -= exact.mean()
    solution = xp.zeros(exact.size, dtype=np.float64)
    solver.factorize(sparse_module(backend).csr_matrix(operator), capture_blocks=True, grid_lengths=lengths)
    converged = solver.solve(xp.asarray(operator @ exact), solution)
    solution = np.asarray(to_host(solution))
    if singular:
        solution = solution - solution.mean()
    return norm_relative_error(solution, exact) if converged else np.inf


def _add_solves(checks, backend, iterations):
    """Solve every window problem; the contrast one again with other coefficients on the same solver (rebind)."""
    for name, (operator, lengths) in _window_problems().items():
        solver, singular = _solver(backend), name in SINGULAR_PROBLEMS
        checks.add_error(f'{backend}_solution_{name}',
                         _solution_error(solver, operator, lengths, backend, singular), SOLUTION_TOLERANCE)
        iterations[f'{backend}_{name}'] = int(solver.last_iters)
        counters = solver.work_counters()
        checks.add(f'{backend}_pseudo_inverse_{name}',
                   counters['geometric_multigrid_coarsest_eigh'] == int(singular))
        if name == 'graded_contrast_3d':
            shape = tuple(length.size for length in lengths)
            changed = _window_operator(lengths, (_block_conductivity(shape, 3.0),) * 3, wall_axes=(2,))
            checks.add_error(f'{backend}_solution_rebound',
                             _solution_error(solver, changed, lengths, backend, False), SOLUTION_TOLERANCE)
            counters = solver.work_counters()
            checks.add(f'{backend}_two_setups', counters['geometric_multigrid_setups'] == 2,
                       value=counters['geometric_multigrid_layouts'])
    checks.add_bound(f'{backend}_uniform_iterations', iterations[f'{backend}_uniform_2d'], UNIFORM_ITERATIONS)


def _hierarchy(operator, lengths, backend, dtype):
    """(GeometricMultigrid set up on the operator in dtype, its backend CSR)."""
    from ...core.backend import sparse_module
    from ...solvers.geometric_multigrid import GeometricMultigrid
    matrix = sparse_module(backend).csr_matrix(operator.astype(dtype))
    hierarchy = GeometricMultigrid(backend)
    hierarchy.setup(matrix, lengths)
    return hierarchy, matrix


def _cycle(hierarchy, residual, backend):
    from ...core.backend import array_module, to_host
    xp = array_module(backend)
    out = xp.zeros(residual.size, dtype=residual.dtype)
    hierarchy.precondition(xp.asarray(residual), out)
    return np.asarray(to_host(out), dtype=np.float64)


# --- checks -----------------------------------------------------------------------------------------------------------

def _check_cpu(_results_by_name):
    """Symmetry and positivity of the cycle, the merged-cell operator of uniform cells, solves and refusals (numpy)."""
    checks, iterations = SubChecks(), {}
    rng = np.random.default_rng(7)
    problems = _window_problems()
    for name, (operator, lengths) in problems.items():
        hierarchy, _ = _hierarchy(operator, lengths, 'cpu', np.float64)
        first, second = (rng.standard_normal(operator.shape[0]) for _ in range(2))
        cycled_first, cycled_second = _cycle(hierarchy, first, 'cpu'), _cycle(hierarchy, second, 'cpu')
        energies = float(first @ cycled_first), float(second @ cycled_second)
        checks.add(f'positive_{name}', min(energies) > 0.0, value=list(energies))
        checks.add_error(f'symmetric_{name}', abs(second @ cycled_first - first @ cycled_second)
                         / np.sqrt(abs(energies[0] * energies[1])), SYMMETRY_TOLERANCE)
        checks.add(f'levels_{name}', hierarchy.n_levels >= 2, value=[list(shape) for shape in hierarchy.level_shapes])
        if name == 'uniform_2d':
            _add_merged_operator(checks, hierarchy)
    _add_solves(checks, 'cpu', iterations)
    _add_refusals(checks, *problems['anisotropic_2d'])
    return checks.result(iterations=iterations)


def _add_merged_operator(checks, hierarchy):
    """Uniform square cells of face conductance g between Dirichlet walls (2 g): the merged cells have the same g and
    walls, so every level repeats the finite-volume operator of its cells."""
    fine, coarse = hierarchy._levels[:2]
    shape = coarse.counts[:2]
    links = np.asarray(coarse.conductance).reshape((2,) + shape) / fine.conductance[0]
    expected, walls = np.ones((2,) + shape), np.zeros(shape)
    expected[0, -1, :] = expected[1, :, -1] = 0.0
    for edge in (np.s_[0, :], np.s_[-1, :], np.s_[:, 0], np.s_[:, -1]):
        walls[edge] += 2.0
    checks.add_error('merged_conductances', np.max(np.abs(links - expected)), COARSE_TOLERANCE)
    checks.add_error('merged_walls', np.max(np.abs(
        np.asarray(coarse.excess).reshape(shape) / fine.conductance[0] - walls)), COARSE_TOLERANCE)


def _add_refusals(checks, operator, lengths):
    """ValueErrors off a plain conductance stencil, and the validate errors that name the feature."""
    import scipy.sparse as sp
    from ...model.schema import get_registry
    from ...model.validate import validate
    n_cells = operator.shape[0]
    corner = sp.coo_matrix(([-1.0, -1.0], ([0, n_cells - 1], [n_cells - 1, 0])), shape=operator.shape)
    positive = operator.copy()
    positive.data[1] = 1.0   # row 0: diagonal, then its +y coupling
    checks.add_raises('refuses_extra_entries',
                      lambda: _solver('cpu').factorize((operator + corner).tocsr(), grid_lengths=lengths))
    checks.add_raises('refuses_positive_coupling',
                      lambda: _solver('cpu').factorize(positive, grid_lengths=lengths))
    checks.add_raises('refuses_missing_grid', lambda: _solver('cpu').factorize(operator))
    checks.add_raises('refuses_mixed', lambda: _solver('cpu', 'mixed').factorize(operator, grid_lengths=lengths))
    registry = get_registry()
    tilted, triangles = _heated_dot_spec(GEOMETRIC), _heated_dot_spec(GEOMETRIC)
    tilted.materials[0].properties['k_xy'] = 0.1
    triangles.mesh = MeshSpec(kind='triangles', dx=1e-4)
    for name, spec, text in (('k_xy', tilted, 'k_xy'), ('triangles', triangles, 'element meshes')):
        errors = [issue.message for issue in validate(spec, registry) if issue.level == 'error']
        checks.add(f'validate_{name}', any(GEOMETRIC in message and text in message for message in errors),
                   value=errors)


def _check_gpu(_results_by_name):
    """Every gpu kernel against its numpy twin (levels, cycle, product; float32 and float64), then the gpu solves."""
    from ...core.backend import array_module, gpu_available, to_host
    if not gpu_available():
        return skip_result('no usable GPU')
    checks, iterations = SubChecks(), {}
    rng = np.random.default_rng(9)
    for name, (operator, lengths) in _window_problems().items():
        for dtype in (np.float64, np.float32):
            tag = f'{name}_{np.dtype(dtype).name}'
            host, _ = _hierarchy(operator, lengths, 'cpu', dtype)
            device, matrix = _hierarchy(operator, lengths, 'gpu', dtype)
            checks.add(f'same_levels_{tag}', host.level_shapes == device.level_shapes)
            errors = {'conductance': 0.0, 'excess': 0.0}
            for host_level, device_level in zip(host._levels, device._levels):
                for part in errors:
                    errors[part] = np.maximum(errors[part], norm_relative_error(   # NaN propagates
                        np.asarray(to_host(getattr(device_level, part)), dtype=np.float64),
                        np.asarray(getattr(host_level, part), dtype=np.float64)))
            checks.add_error(f'conductance_{tag}', errors['conductance'], CONDUCTANCE_PARITY_TOLERANCE)
            checks.add_error(f'excess_{tag}', errors['excess'], EXCESS_PARITY_TOLERANCE)
            residual = rng.standard_normal(operator.shape[0]).astype(dtype)
            if name in SINGULAR_PROBLEMS:
                residual -= residual.mean()
            checks.add_error(f'cycle_{tag}', norm_relative_error(_cycle(device, residual, 'gpu'),
                                                                 _cycle(host, residual, 'cpu')),
                             CYCLE_PARITY_TOLERANCE)
            xp = array_module('gpu')
            vector, out = xp.asarray(residual), xp.zeros(residual.size, dtype=dtype)
            device.product(vector, out)
            checks.add_error(f'product_{tag}', norm_relative_error(to_host(out), to_host(matrix @ vector)),
                             PRODUCT_TOLERANCES[np.dtype(dtype).name])
    _add_solves(checks, 'gpu', iterations)
    return checks.result(iterations=iterations)


# --- heated 3D layer stack --------------------------------------------------------------------------------------------

def _layer_stack_spec(run_name):
    """Oxide film with a buried conductor and a heater on a silicon base held at the sink temperature, convection on
    top; 'direct': cpu backend, a sparse_direct node (host SuperLU), else exact_cg with geometric_multigrid."""
    size, height = LAYER_SIZE, LAYER_HEIGHT

    def box(name, low, high, z_low, z_high):
        return GeometrySpec(name, 'box', {'x0': low * size, 'y0': low * size, 'z0': z_low * height,
                                          'x1': high * size, 'y1': high * size, 'z1': z_high * height})
    spec = ModelSpec(
        title=f'Heated layer stack, graded mesh ({run_name})',
        domain=DomainSpec(size_x=size, size_y=size, size_z=height),
        geometry=[box('film', 0.0, 1.0, 0.5, 1.0), box('heater', 0.4, 0.6, 0.8, 0.9)],
        materials=[MaterialSpec('silicon', properties={'k': 140.0}, selection=['all']),
                   MaterialSpec('oxide', properties={'k': 1.4}, selection=['film']),
                   MaterialSpec('metal', properties={'k': 200.0}, selection=['heater'])],
        physics=[PhysicsSpec(PHYSICS_NAME, HEAT_TYPE_NAME, features=[
            FeatureSpec('sink', 'temperature', ['z_lo'], {'temperature': SINK_TEMPERATURE}),
            FeatureSpec('air', 'convection', ['z_hi'], {'h': 1e3, 'T_ext': SINK_TEMPERATURE}),
            FeatureSpec('power', 'heat_source', ['heater'], {'Q': 1e12})])],
        mesh=MeshSpec(mode='nonuniform', dx=LAYER_CELL, max_ratio=1.4,
                      refinements=[RefinementSpec('heater', 2.0 * LAYER_FINE_CELL, 0.0, dx_z=LAYER_FINE_CELL)]),
        solver_defaults=SolverDefaultsSpec(backend='gpu' if run_name == 'geometric_gpu' else 'cpu'),
        study=StudySpec(type=STATIONARY_STUDY))
    if run_name != 'direct':
        return with_exact_cg(spec, preconditioner=GEOMETRIC)
    spec.solvers = [SolverSpec('direct', 'sparse_direct')]
    spec.physics[0].solvers = {'linear': 'direct'}
    return spec


def _layer_stack_runs():
    return {run_name: _layer_stack_spec(run_name) for run_name in LAYER_RUNS}


def _check_layer_stack(results_by_name):
    """max |T - T_direct| / rise of every geometric_multigrid run; raises unless the reference is SuperLU and the runs
    used converged geometric levels."""
    reference_role = solver_role(results_by_name['direct'], PHYSICS_NAME)
    if reference_role.get('backend') != 'cpu' or reference_role.get('type') != 'sparse_direct':
        raise ValueError(f"expected a cpu sparse_direct reference, summary 'solvers' records {reference_role!r}")
    fields = {name: np.asarray(results.field(TEMPERATURE_FIELD).values, dtype=np.float64)
              for name, results in results_by_name.items()}
    rise = float(np.max(fields['direct'])) - SINK_TEMPERATURE
    checks, counters_by_run = SubChecks(), {}
    for name in LAYER_RUNS[1:]:
        if name not in fields:   # the gpu run without a GPU
            continue
        counters = counters_by_run[name] = solver_role(results_by_name[name], PHYSICS_NAME).get('counters') or {}
        if counters.get('geometric_multigrid_levels', 0) < 2 or counters.get('unconverged_solves', 1) != 0:
            raise ValueError(f'{name}: expected converged solves on >= 2 geometric levels, counters {counters!r}')
        checks.add_error(name, np.max(np.abs(fields[name] - fields['direct'])) / rise, LAYER_FIELD_TOLERANCE)
    return checks.result(peak_rise_K=rise, counters=counters_by_run)


GEOMETRIC_MULTIGRID_SELFTEST_CASES = (
    SelfTestCase(
        name='geometric_multigrid_cpu',
        label='Geometric multigrid: cycle, solves and refusals (numpy)',
        description=('The numpy twins of the matrix-free geometric multigrid preconditioner on synthetic 5 / 7-point '
                     'window operators: 256 x 256 uniform cells between walls, a graded 3D window with a 100x block '
                     'and 3 % held cells, a 1000:1 anisotropic one with C/dt, a floating (singular) one and a line of '
                     'cells. One cycle must be symmetric (<y, M x> = <x, M y> to float32 round-off) and positive; '
                     'merged uniform cells must give the finite-volume operator of cells twice as large (same face '
                     'conductance g, walls 2 g, exact in the formula); double CG to '
                     f'{EXACT_CG_TOLERANCE:g} must recover a random exact solution to {SOLUTION_TOLERANCE:g} (stop x '
                     'condition number), again after the coefficients changed on the same solver, within '
                     f'{UNIFORM_ITERATIONS} iterations on the uniform window. Extra entries, positive couplings, a '
                     'missing grid and mixed precision raise ValueError; validate names k_xy and element meshes. '
                     'Passes when no sub-check fails.'),
        specs=dict,
        check=_check_cpu,
        backends=('cpu',)),
    SelfTestCase(
        name='geometric_multigrid_gpu',
        label='Geometric multigrid: gpu kernels equal their numpy twins',
        description=('The same window operators in float64 and float32 on both backends: level conductances '
                     f'({CONDUCTANCE_PARITY_TOLERANCE:g}) and excess ({EXCESS_PARITY_TOLERANCE:g}: a transfer weight '
                     'at a rounding tie may differ by one of its 256 units), one V-cycle '
                     f'({CYCLE_PARITY_TOLERANCE:g}) and the matrix-free product against the CSR product, then the '
                     'solves of geometric_multigrid_cpu through the fused iteration in captured CUDA graphs, with the '
                     'rebind to changed coefficients. Passes when no sub-check fails; skipped without a GPU.'),
        specs=dict,
        check=_check_gpu,
        backends=('gpu',)),
    SelfTestCase(
        name='heat_geometric_multigrid_3d',
        label='Heat: geometric multigrid on a graded 3D layer stack',
        description=(f'A {LAYER_SIZE * 1e6:g} um square, {LAYER_HEIGHT * 1e6:g} um thick stack (oxide k = 1.4 on '
                     'silicon k = 140, a buried heated metal block k = 200) on a heat sink with convection on top, '
                     'meshed at 1-2 um around the heater and graded to '
                     f'{LAYER_CELL * 1e6:g} um, solved by host SuperLU (the exact reference) and by '
                     f'double CG with the geometric multigrid preconditioner (tolerance {EXACT_CG_TOLERANCE:g}) on '
                     'the gpu and on the cpu backend. Passes when the temperature agrees with the SuperLU field to '
                     f'{LAYER_FIELD_TOLERANCE:g} of the peak rise (float32 output steps) on >= 2 levels.'),
        specs=_layer_stack_runs,
        check=_check_layer_stack,
        backends=('cpu', 'gpu')),
)
