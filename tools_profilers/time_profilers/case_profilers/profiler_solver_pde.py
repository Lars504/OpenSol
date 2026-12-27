"""Profile coefficient_form_pde on the gpu backend: the Newton loop of physics/pde/solver.py (host element assembly, the
Jacobian factor refreshed by SparseDirectSolver.factorize_values, the solve) on -div((1 + u^2) grad u) = 20, u = 0 on
the faces, quadratic elements. Runs (unknowns about): 'stationary_2d' the unit square (8e4), 'stationary_3d' the unit
cube (3e4), 'transient_2d' the square with d_a = 1, 10 BDF2 steps from u = 0 (3.7e4). Each on a cudss node (Automatic:
host SuperLU, --automatic-solvers; --compare back_end=scipy_splu,cudss for both). Estimated at about 60 s, most of it
host assembly; --warmup runs coarse meshes of the three first. Physics rows: _assemble (assembly), _factorize
(factorisation), _newton without them (solves, update).
--kernels: no model run; the previous factorisation route (a host CSR handed to factorize_host at every iteration: index
comparison, probe solve) against factorize_values, each on scipy_splu and on cudss, for the same
problems on structured meshes of 4.0e4 (2D), 9.3e3 (3D) and 1.0e4 (transient) unknowns. First the recorded Jacobians of
one solve, factorised in turn by every route on one right-hand side (the first, which plans, apart; the solve column
holds the deferred accuracy check of factorize_values), then the whole solve per route: seconds per phase, Newton
iterations, factorisations, cuDSS plans and the largest relative difference from the first route listed.
Estimated below 60 s. --large adds 3.6e5 (2D) and 6.9e4 (3D, cudss only) unknowns: several minutes, a few GB of factor.
Estimates, not measurements: on cudss factorize_values should win at every size (most where index comparison and probe
weigh against a small factor); cudss should pass scipy_splu from about 3e4 unknowns in 2D and 5e3 in 3D; on scipy_splu
both routes factorise the same matrix (ratio 1). Run from any folder:
python profiler_solver_pde.py [--warmup] [--runs NAME ...] [--no-cprofile] [--compare back_end=scipy_splu,cudss]
python profiler_solver_pde.py --kernels [--large]"""
import functools
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import profiler_harness  # noqa: E402
from profiler_harness import SOLVER_ROLE_PARTS, STUDY_PARTS, main  # noqa: E402

COEFFICIENTS = {'c': '1 + u**2', 'f': '20'}
TIME_STEP, N_STEPS = 0.01, 10   # s
ELEMENT = {'stationary_2d': 0.0075, 'stationary_3d': 0.07, 'transient_2d': 0.011}   # m, uniform mesh size
WARMUP_ELEMENT = {'stationary_2d': 0.1, 'stationary_3d': 0.25, 'transient_2d': 0.1}   # m
# --kernels: (label, dimension, cells per axis, transient); (2 cells + 1)^dimension unknowns before the fixed faces
KERNEL_CASES = (('2D P2', 2, 100, False), ('3D P2', 3, 10, False), ('2D P2 transient', 2, 50, True))
LARGE_CASES = (('2D P2, large', 2, 300, False), ('3D P2, large', 3, 20, False))
SPLU_3D_UNKNOWNS = 4e4          # above it the 3D cases skip scipy_splu (minutes per factorisation)
BACK_ENDS = ('scipy_splu', 'cudss')
ROUTES = ('previous', 'values')


def _specs(element=ELEMENT):
    from open_sol.core.constants import TETRAHEDRON_MESH
    from open_sol.model.schema import TIME_DEPENDENT_STUDY
    from open_sol.model.selftest_helpers import with_direct_node
    from open_sol.model.spec import (DomainSpec, FeatureSpec, MeshSpec, ModelSpec, PhysicsSpec, SolverDefaultsSpec,
                                     StudySpec)
    from open_sol.physics.pde.selftests import CUBE_FACES, TYPE_NAME, _coefficients, _square_spec, _walls
    specs = {
        'stationary_2d': _square_spec('Profile: nonlinear PDE, square', [_coefficients(**COEFFICIENTS), _walls()],
                                      element=element['stationary_2d']),
        'stationary_3d': ModelSpec(
            title='Profile: nonlinear PDE, cube', domain=DomainSpec(size_x=1.0, size_y=1.0, size_z=1.0),
            physics=[PhysicsSpec('pde', TYPE_NAME, settings={'n_variables': 1}, features=[
                _coefficients(**COEFFICIENTS),
                FeatureSpec('walls', 'dirichlet', list(CUBE_FACES), {'equation': 1, 'value': '0'})])],
            meshes=[MeshSpec(name='mesh', kind=TETRAHEDRON_MESH, mode='uniform', dx=element['stationary_3d'])]),
        'transient_2d': _square_spec(
            'Profile: nonlinear PDE, transient', [_coefficients(d_a='1', **COEFFICIENTS), _walls()],
            {'time_mode': 'transient', 'time_step': TIME_STEP}, element['transient_2d'],
            StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': N_STEPS * TIME_STEP, 'n_snapshots': 1}))}
    for spec in specs.values():
        spec.solver_defaults = SolverDefaultsSpec(backend='gpu')
        with_direct_node(spec, 'cudss')
    return specs


# ---- --kernels: the previous factorisation route against factorize_values, scipy_splu against cudss ----
def _physics(dimension, cells, transient, back_end):
    """CoefficientFormPDEPhysics of the profiled problem on a structured P2 mesh of the unit square / cube (no model
    layer), finalized."""
    import numpy as np
    from open_sol.fem.domain import TriangleDomain
    from open_sol.fem.domain3d import TetrahedronDomain
    from open_sol.fem.mesh3d import structured_box_mesh
    from open_sol.fem.selftests_harmonic import _rectangle_mesh
    from open_sol.physics.pde.solver import CoefficientFormPDEPhysics
    from open_sol.solvers.sparse_direct import SparseDirectSolver
    ticks = np.linspace(0.0, 1.0, cells + 1)
    if dimension == 3:
        mesh = structured_box_mesh(ticks, ticks, ticks)
        domain, sides = TetrahedronDomain(mesh, backend='gpu'), mesh.face_elements
    else:
        mesh = _rectangle_mesh(ticks, ticks)
        domain, sides = TriangleDomain(mesh, backend='gpu'), mesh.edge_elements
    settings = {'time_mode': 'transient', 'time_step': TIME_STEP} if transient else {}
    physics = CoefficientFormPDEPhysics(domain, 1, 2, linear_solver=SparseDirectSolver(back_end, backend='gpu'),
                                        **settings)
    everywhere = np.ones(mesh.n_elements, dtype=bool)
    physics.add_coefficients('coefficients', 0, everywhere, {**COEFFICIENTS, **({'d_a': '1'} if transient else {})})
    physics.add_dirichlet('walls', 0, np.flatnonzero(sides[:, 1] < 0), '0')
    physics.finalize()
    return physics


def _previous_route(physics, data, previous):
    """The factorisation of a Newton iteration before factorize_values: a new CSR of the free block, whose pattern
    factorize_host compares and whose factor it probes."""
    matrix = physics.space.pattern.reduced(data)
    return physics.linear_solver.factorize_host(matrix, real=True, previous=previous)


def _values_route(physics, data, previous):
    return type(physics)._factorize_jacobian(physics, data, previous)


_ROUTE_CALLS = {'previous': _previous_route, 'values': _values_route}


def _solve(physics, transient):
    """The case's whole solve."""
    if not transient:
        physics.step(0.0)
        return
    for step in range(N_STEPS):
        physics.step(step * TIME_STEP, TIME_STEP)


def _timed(call):
    """(result, seconds) of call() between device synchronisations."""
    from open_sol.core.backend import synchronize
    synchronize('gpu')
    start = time.perf_counter()
    result = call()
    synchronize('gpu')
    return result, time.perf_counter() - start


def _recorded_jacobians(dimension, cells, transient):
    """(physics, pattern data of every Jacobian of one cudss solve, at most 8)."""
    physics = _physics(dimension, cells, transient, 'cudss')
    recorded = []

    def record(data, previous):
        if len(recorded) < 8:
            recorded.append(data.copy())
        return _values_route(physics, data, previous)
    physics._factorize_jacobian = record
    _solve(physics, transient)
    return physics, recorded


def _compare_jacobians(case, back_ends):
    """Print factor and solve milliseconds of every route on the same Jacobians and the solutions' differences."""
    import numpy as np
    from open_sol.solvers.cudss_factor import release_factor
    from open_sol.solvers.sparse_direct import SparseDirectSolver
    label, dimension, cells, transient = case
    physics, jacobians = _recorded_jacobians(dimension, cells, transient)
    release_factor(physics._factor)
    if len(jacobians) < 3:
        raise RuntimeError(f'{label}: {len(jacobians)} Jacobians recorded, at least 3 needed')
    pattern = physics.space.pattern
    rhs = np.random.default_rng(1).standard_normal(pattern.n_free)
    print(f'\n{label}: {physics.mesh.n_elements} elements, {pattern.n_free} free unknowns, '
          f'{pattern.reduced_indices.size} entries; {len(jacobians)} recorded Jacobians, medians after the first\n'
          f"  {'ms':<24}{'first':>10}{'factorise':>11}{'solve':>9}{'sum':>10}{'previous / this':>17}"
          f"{'difference':>12}", flush=True)
    reference = None
    for back_end in back_ends:
        previous_sum = None
        for route in ROUTES:
            physics.linear_solver = SparseDirectSolver(back_end, backend='gpu')
            factor, seconds, solutions = None, [], []
            for data in jacobians:
                factor, factor_seconds = _timed(functools.partial(_ROUTE_CALLS[route], physics, data, factor))
                solution, solve_seconds = _timed(functools.partial(factor.solve_host, rhs))
                seconds.append((factor_seconds, solve_seconds))
                solutions.append(np.asarray(solution, dtype=np.float64).reshape(-1))
            release_factor(factor)
            if reference is None:
                reference = solutions
            difference = max(float(np.abs(found - expected).max() / np.abs(expected).max())
                             for found, expected in zip(solutions, reference))
            factor_ms, solve_ms = (1e3 * statistics.median(column) for column in zip(*seconds[1:]))
            both = factor_ms + solve_ms
            previous_sum = both if previous_sum is None else previous_sum
            print(f'  {back_end + ", " + route:<24}{1e3 * sum(seconds[0]):>10.2f}{factor_ms:>11.2f}{solve_ms:>9.2f}'
                  f'{both:>10.2f}{previous_sum / both:>17.2f}{difference:>12.1e}', flush=True)


def _compare_runs(case, back_ends):
    """Print the whole solve of every route: seconds per phase, counts, the difference of the final values."""
    import numpy as np
    from open_sol.solvers.cudss_factor import release_factor
    label, dimension, cells, transient = case
    print(f"  {'whole solve, s':<24}{'total':>10}{'assembly':>11}{'factorise':>11}{'solve+rest':>12}{'iterations':>12}"
          f"{'factors':>9}{'plans':>7}{'previous / this':>17}{'difference':>12}", flush=True)
    reference = None
    for back_end in back_ends:
        previous_total = None
        for route in ROUTES:
            physics = _physics(dimension, cells, transient, back_end)
            physics._factorize_jacobian = functools.partial(_ROUTE_CALLS[route], physics)
            phases = {'_assemble': 0.0, '_factorize': 0.0}

            def clocked(name, method):
                def call(*arguments, **options):
                    result, seconds = _timed(lambda: method(*arguments, **options))
                    phases[name] += seconds
                    return result
                return call
            for name in phases:
                setattr(physics, name, clocked(name, getattr(physics, name)))
            _, total = _timed(lambda: _solve(physics, transient))
            release_factor(physics._factor)
            values = physics.values
            reference = values if reference is None else reference
            previous_total = total if previous_total is None else previous_total
            counters = physics.linear_solver.work_counters()
            print(f"  {back_end + ', ' + route:<24}{total:>10.3f}{phases['_assemble']:>11.3f}"
                  f"{phases['_factorize']:>11.3f}{total - sum(phases.values()):>12.3f}"
                  f"{physics.counters['newton_iterations']:>12d}{physics.counters['factorizations']:>9d}"
                  f"{counters.get('cudss_plans', 0):>7d}{previous_total / total:>17.2f}"
                  f'{np.abs(values - reference).max() / np.abs(reference).max():>12.1e}', flush=True)


def compare_kernels(large):
    """--kernels: every case on both routes and both back ends."""
    from open_sol.core.backend import gpu_available
    from open_sol.solvers.cudss_factor import cudss_available
    if not (gpu_available() and cudss_available()):
        raise SystemExit('--kernels compares cuDSS with SuperLU: it needs a CUDA device and nvmath-python')
    for case in KERNEL_CASES + (LARGE_CASES if large else ()):
        _, dimension, cells, _ = case
        skip_splu = dimension == 3 and (2 * cells + 1) ** 3 > SPLU_3D_UNKNOWNS
        back_ends = tuple(name for name in BACK_ENDS if not (skip_splu and name == 'scipy_splu'))
        _compare_jacobians(case, back_ends)
        _compare_runs(case, back_ends)


PHYSICS = 'open_sol.physics.pde.solver:CoefficientFormPDEPhysics'
SPACE = 'open_sol.fem.coefficient_pde:CoefficientSpace'
PARTS = STUDY_PARTS + SOLVER_ROLE_PARTS + tuple((f'{PHYSICS}.{method}', f'physics: {method}') for method in (
    'finalize', 'step', '_newton', '_assemble', '_domain_terms', '_assemble_fluxes', '_factorize',
    '_factorize_jacobian', '_publish',
)) + tuple((f'{SPACE}.{method}', f'space: {method}') for method in (
    'build_pattern', 'geometry', 'interpolate', 'residual_blocks', 'jacobian_blocks', 'scatter_vector', 'add_jacobian',
)) + (
    ('open_sol.solvers.sparse_direct:SparseDirectSolver.factorize_values', 'role: factorize_values'),
)

if __name__ == '__main__':
    if '--kernels' in sys.argv[1:] and not profiler_harness.CHECK_ONLY:
        compare_kernels('--large' in sys.argv[1:])
    else:
        sys.argv = [argument for argument in sys.argv if argument not in ('--kernels', '--large')]
        main('pde', PARTS, __doc__, case=None, specs=_specs, warmup_specs=lambda: _specs(WARMUP_ELEMENT))
