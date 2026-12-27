"""Profile the preconditioners of the tensor DiffusionSystem's CG on the gpu: 3D heat in a 1 mm cube (sink below,
convection above, a heated box under the top face) with pcg preconditioner geometric_multigrid (matrix-free, merged
cells), multigrid (smoothed aggregation, the Automatic one) and jacobi, double precision, default tolerance. Windows:
'uniform' (silicon, cubic cells), 'graded' (cells 8 x finer around the heater, ratio 1.2) and 'contrast' (uniform cells,
a buried oxide layer 100 x less conducting with a silicon post through it, edges off the cell pairs).
Sizes: 24^3 (~1.4e4 cells, small end; its runs come first and carry the kernel compiles), 64^3 (~2.6e5) and 128^3
(~2.1e6); --large adds 200^3 (8e6 cells, several GB of device memory; without jacobi). By estimate the default run takes
under a minute.

Default: whole model runs under the harness (phases: study, DiffusionSystem assembly, PCGSolver.factorize = setup,
PCGSolver.solve, transfers, outputs). --kernels: the solver alone on identical input: every window's operator,
right-hand side and start as the model run hands them to the solver, then per preconditioner the setup of a new solver,
the setup again on the same solver (a re-assembly), the first solve (captures its CUDA graph), the time per iteration of
the replayed solve, the iterations, time ratios to multigrid and the largest relative difference of the solutions from
multigrid's; written to out/diffusion_multigrid_kernels/report.txt and results.json (a first multigrid setup below
pcg.MULTIGRID_MIN_UNKNOWNS binds Jacobi: read 'again' there). Run from any folder:
python profiler_solver_diffusion_multigrid.py [--large] [--kernels [--tolerance T] [--repeat N]] [--no-cprofile]"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from profiler_diffusion_parts import (COMMON_PARTS, TENSOR_DIFFUSION_PARTS, main, methods,  # noqa: E402
                                      pop_option)
from profiler_harness import OUT_ROOT  # noqa: E402

PRECONDITIONERS = ('multigrid', 'geometric_multigrid', 'jacobi')   # the first is the reference of the comparison
WINDOWS = ('uniform', 'graded', 'contrast')
SMALL, SIZES, LARGE = 24, (64, 128), 200   # cells per axis (graded: about as many)
EDGE = 1e-3                                # m
SINK_TEMPERATURE = 300.0                   # K
K_SILICON, K_OXIDE = 140.0, 1.4            # W/(m*K)
HEATER = (0.45, 0.55, 0.9)                 # x and y range, lower z (to the top face), in EDGE
HEATER_POWER_DENSITY = 1e11                # W/m^3: 0.1 W in the heater box, a rise of some K
KERNELS_TOLERANCE = 1e-10                  # --kernels: relative residual, so that the solutions compare


def _box(name, x, y, z):
    from open_sol.model.spec import GeometrySpec
    return GeometrySpec(name, 'box', {'x0': x[0] * EDGE, 'y0': y[0] * EDGE, 'z0': z[0] * EDGE,
                                      'x1': x[1] * EDGE, 'y1': y[1] * EDGE, 'z1': z[1] * EDGE})


def _spec(window, cells, preconditioner):
    """The heated cube on ~cells^3 cells with a pcg node of the preconditioner."""
    from open_sol.model.schema import STATIONARY_STUDY
    from open_sol.model.spec import (DomainSpec, FeatureSpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                                     RefinementSpec, SolverSpec, StudySpec)
    lateral, top = HEATER[:2], (HEATER[2], 1.0)
    geometry = [_box('heater', lateral, lateral, top)]
    materials = [MaterialSpec('silicon', properties={'k': K_SILICON}, selection=['all'])]
    mesh = MeshSpec(mode='uniform', dx=EDGE / cells)
    if window == 'graded':
        # ~0.4 cells across the heater, ~0.45 cells in the coarse rest, ~13 in the grading: ~cells per axis
        mesh = MeshSpec(mode='nonuniform', dx=2.0 * EDGE / cells, max_ratio=1.2,
                        refinements=[RefinementSpec('heater', EDGE / (4.0 * cells), 0.0)])
    elif window == 'contrast':
        geometry += [_box('film', (0.0, 1.0), (0.0, 1.0), (0.53, 0.74)), _box('post', (0.31, 0.42), (0.36, 0.47),
                                                                              (0.53, 0.74))]
        materials += [MaterialSpec('oxide', properties={'k': K_OXIDE}, selection=['film']),
                      MaterialSpec('plug', properties={'k': K_SILICON}, selection=['post'])]
    return ModelSpec(
        title=f'Heated cube, {window} {cells}^3, {preconditioner}',
        domain=DomainSpec(size_x=EDGE, size_y=EDGE, size_z=EDGE), geometry=geometry, materials=materials,
        physics=[PhysicsSpec('heat', 'heat', solvers={'linear': 'cg'}, features=[
            FeatureSpec('sink', 'temperature', ['z_lo'], {'temperature': SINK_TEMPERATURE}),
            FeatureSpec('air', 'convection', ['z_hi'], {'h': 10.0, 'T_ext': SINK_TEMPERATURE}),
            FeatureSpec('power', 'heat_source', ['heater'], {'Q': HEATER_POWER_DENSITY})])],
        mesh=mesh, solvers=[SolverSpec('cg', 'pcg', {'precision': 'double', 'preconditioner': preconditioner})],
        study=StudySpec(type=STATIONARY_STUDY))


def _cases(large):
    """[(window, cells, preconditioners)] of the run."""
    cases = [('uniform', SMALL, PRECONDITIONERS)]
    cases += [(window, cells, PRECONDITIONERS) for cells in SIZES for window in WINDOWS]
    if large:
        cases += [(window, LARGE, PRECONDITIONERS[:2]) for window in WINDOWS]
    return cases


def _specs(large):
    return {f'{window}_{cells}_{preconditioner}': _spec(window, cells, preconditioner)
            for window, cells, preconditioners in _cases(large) for preconditioner in preconditioners}


def _warmup_specs():
    """--warmup: every kernel compiles on the small window."""
    return {f'warmup_{preconditioner}': _spec('uniform', SMALL, preconditioner) for preconditioner in PRECONDITIONERS}


PARTS = COMMON_PARTS + TENSOR_DIFFUSION_PARTS + methods('open_sol.physics.heat.solver:HeatPhysics', (
    'prepare', 'finalize', 'step', '_assemble', 'heat_flux_magnitude',
), 'heat')


# --- --kernels: the solver alone on identical input -------------------------------------------------------------------

def _captured_system(window, cells):
    """(operator, rhs, start, cell lengths) of the first CG solve of the model run: device copies."""
    from open_sol import api
    from open_sol.solvers.pcg import PCGSolver
    captured = {}
    factorize, solve = PCGSolver.factorize, PCGSolver.solve

    def recorded_factorize(solver, operator, *args, **kwargs):
        if 'operator' not in captured:
            captured['operator'], captured['lengths'] = operator.copy(), kwargs['grid_lengths']
        return factorize(solver, operator, *args, **kwargs)

    def recorded_solve(solver, rhs, solution, *args, **kwargs):
        if 'rhs' not in captured:
            captured['rhs'], captured['start'] = rhs.copy(), solution.copy()
        return solve(solver, rhs, solution, *args, **kwargs)
    PCGSolver.factorize, PCGSolver.solve = recorded_factorize, recorded_solve
    try:
        results = api.run(_spec(window, cells, 'geometric_multigrid'), backend='gpu', save_arrays=False)
        results.close()
    finally:
        PCGSolver.factorize, PCGSolver.solve = factorize, solve
    return tuple(captured[key] for key in ('operator', 'rhs', 'start', 'lengths'))


def _measured(preconditioner, system, tolerance, repeat):
    """(record, solution on the device) of one preconditioner: a new solver set up, set up again and solved."""
    from open_sol.core.backend import synchronize
    from open_sol.solvers.pcg import PCGSolver
    operator, rhs, start, lengths = system
    solver = PCGSolver(precision='double', tolerance=tolerance, max_iterations=200_000, backend='gpu',
                       label=lambda: preconditioner, preconditioner=preconditioner)
    inverse_diagonal = None if solver.ignores_preconditioner else 1.0 / operator.diagonal()
    solution = start.copy()

    def seconds(call):
        synchronize('gpu')
        started = time.perf_counter()
        call()
        synchronize('gpu')
        return time.perf_counter() - started

    def factorize():
        solver.factorize(operator, inverse_diagonal, capture_blocks=True, grid_lengths=lengths)

    def solve():
        if not solver.solve(rhs, solution):
            raise RuntimeError(f'{preconditioner}: no convergence to {tolerance:g} in {solver.last_iters} iterations')
    record = {'setup_seconds': seconds(factorize), 'setup_again_seconds': seconds(factorize),
              'first_solve_seconds': seconds(solve), 'iterations': int(solver.last_iters)}
    replayed = []
    for _ in range(repeat):
        solution[...] = start
        replayed.append(seconds(solve))
    record['seconds_per_iteration'] = min(replayed) / max(int(solver.last_iters), 1)
    record['total_seconds'] = record['setup_seconds'] + record['first_solve_seconds']
    counters = solver.work_counters()
    record['hierarchy_bytes'] = counters.get(f'{preconditioner}_device_bytes', 0)
    return record, solution


def _kernels_table(records):
    lines = [f'{"window":>14s} {"cells":>9s} {"preconditioner":>20s} {"setup ms":>9s} {"again ms":>9s} {"iter":>5s} '
             f'{"ms/iter":>8s} {"solve ms":>9s} {"total ms":>9s} {"speed-up":>8s} {"max diff":>9s} {"MB":>7s}']
    for record in records:
        lines.append(
            f'{record["window"]:>14s} {record["n_cells"]:9d} {record["preconditioner"]:>20s} '
            f'{1e3 * record["setup_seconds"]:9.1f} {1e3 * record["setup_again_seconds"]:9.1f} '
            f'{record["iterations"]:5d} {1e3 * record["seconds_per_iteration"]:8.3f} '
            f'{1e3 * record["first_solve_seconds"]:9.1f} {1e3 * record["total_seconds"]:9.1f} '
            f'{record["speed_up"]:8.2f} {record["relative_difference"]:9.1e} {record["hierarchy_bytes"] / 1e6:7.1f}')
    lines.append(f'speed-up = total of {PRECONDITIONERS[0]} / total; max diff = max |x - x_{PRECONDITIONERS[0]}| / '
                 f'max |x_{PRECONDITIONERS[0]}|; again = setup after a re-assembly on the same solver')
    return '\n'.join(lines)


def kernels_main(large, tolerance, repeat):
    """The --kernels comparison (docstring); every preconditioner runs once untimed per window first (compiles)."""
    from open_sol.core.backend import gpu_available
    if not gpu_available():
        raise SystemExit('--kernels needs a CUDA device')
    import cupy as cp
    records = []
    for window, cells, preconditioners in _cases(large):
        system = _captured_system(window, cells)
        reference = None
        for preconditioner in preconditioners:
            _measured(preconditioner, system, tolerance, 1)
            record, solution = _measured(preconditioner, system, tolerance, repeat)
            if reference is None:
                reference, reference_total = solution, record['total_seconds']
            difference = float(cp.max(cp.abs(solution - reference)) / cp.max(cp.abs(reference)))
            records.append({'window': f'{window}_{cells}', 'n_cells': int(solution.size),
                            'preconditioner': preconditioner, 'relative_difference': difference,
                            'speed_up': reference_total / record['total_seconds'], **record})
            print(f'{window}_{cells} {preconditioner}: done', flush=True)
        del system, solution, reference
        cp.get_default_memory_pool().free_all_blocks()
    folder = OUT_ROOT / ('diffusion_multigrid_kernels' + ('_large' if large else ''))
    folder.mkdir(parents=True, exist_ok=True)
    table = _kernels_table(records)
    (folder / 'report.txt').write_text(f'pcg double, tolerance {tolerance:g}\n{table}\n', encoding='utf-8')
    (folder / 'results.json').write_text(json.dumps(records, indent=1), encoding='utf-8')
    print(f'{table}\nwritten to {folder}')


def _pop_flag(name):
    """Whether '--name' was given (removed from sys.argv: the harness parser never sees it)."""
    flag = f'--{name}'
    given = flag in sys.argv
    if given:
        sys.argv.remove(flag)
    return given


if __name__ == '__main__':
    with_large = _pop_flag('large')
    if _pop_flag('kernels'):
        kernels_main(with_large, pop_option('tolerance', KERNELS_TOLERANCE), pop_option('repeat', 3, int))
    else:
        main('diffusion_multigrid' + ('_large' if with_large else ''), PARTS, __doc__, case=None,
             specs=lambda: _specs(with_large), warmup_specs=_warmup_specs)
