"""Profile pressure_acoustics_bem_3d on the gpu: a plane wave on a rigid sphere (radius 0.1 m, k a = 1 and pi, probes,
far field and the element field) on gmsh tetrahedra (needs gmsh). Runs (panels n about; matrix 16 n^2 bytes):
'panels_2000' (n 1.9e3; 0.06 GB) and 'panels_6000' (6e3; 0.6 GB), with --large instead 'panels_12000' (1.2e4; 2.3 GB,
3.5 GB with --precision mixed). The parts split assembly / LU / substitution / refinement / fields. About 30 s by
estimate (the double LU of n = 6e3 at 1/64 double rate dominates), --large several minutes in double.
The whole run on the other routes: profiler_solver_acoustic_bem_3d_mixed.py or --precision mixed (complex64 LU and GMRES
refinement; double is the previous solver) and --double-field (the float64 element field, the previous evaluation).
--kernels instead, no model run and no gmsh, on a curved ball of 1.7e3 and 6.9e3 panels (--large: 1.2e4; a host copy of
the matrix, 16 n^2 bytes, beside the 24 n^2 on the device): the double and the mixed dense solve of the same matrix, well
conditioned (k a = 1, Burton-Miller) and next to a fictitious resonance (k a = pi, the conventional equation alone), and the
float64 and float32 element field at the same 2e3 and 2e4 points: seconds, ratio, GMRES iterations, largest relative
difference. Estimated, not measured: the mixed solve pays from about 1e3 panels on consumer cards (double at 1/32 -
1/64 rate), the float32 field from about 1e6 point-panel pairs. Run from any folder:
python profiler_solver_acoustic_bem_3d.py [--large] [--precision mixed] [--double-field] [--warmup] [--no-cprofile]
python profiler_solver_acoustic_bem_3d.py --kernels [--large]"""
import math
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import profiler_harness  # noqa: E402
from profiler_diffusion_parts import COMMON_PARTS, functions, main, methods  # noqa: E402

SPHERE_SIZES = {'panels_2000': 0.025, 'panels_6000': 0.014}   # m: element size on the sphere, 4 panels per face
LARGE_SIZES = {'panels_12000': 0.0099}
BALL_CELLS = (6, 12)          # --kernels: 48 cells^2 panels
LARGE_CELLS = (16,)
WARM_CELLS = 6                # the dropped solves
KERNEL_POINTS = (2_000, 20_000)
KERNEL_REPEATS = 3            # timed calls after a dropped one
ONE_SOLVE_PANELS = 3_000      # above: one timed solve per route

PARTS = COMMON_PARTS + functions('open_sol.physics.acoustics.bem3d', (
    'boundary_system', 'self_terms', '_near_parts', 'field_values', 'far_field'), 'bem3d') + functions(
    'open_sol.physics.acoustics.bem3d_field', ('element_field',), 'bem3d_field') + functions(
    'open_sol.solvers.dense_lu', ('_operator_norm',), 'dense_lu') + functions(
    'open_sol.solvers.cudss_factor', ('gmres_refine',), 'refinement') + methods(
    'open_sol.physics.acoustics.solver_bem3d:PressureAcousticsBEMPhysics3D', (
        'finalize', 'solve_frequency_response', '_incident', '_record', '_show', '_element_values'), 'physics')


def _spec(size):
    """The rigid-sphere run of selftest pressure_acoustics_bem_3d_sphere with elements of `size` on the sphere."""
    from open_sol.physics.acoustics import selftests_bem3d
    spec = selftests_bem3d._model_spec('hard')
    spec.solver_defaults.backend = 'gpu'
    spec.meshes[0].refinements[0].dx = size
    return spec


def _median_seconds(call, repeats=KERNEL_REPEATS, before=None):
    """Median wall seconds of `repeats` calls (device idle at each clock read), before() untimed ahead of each."""
    from open_sol.core.backend import synchronize
    seconds = []
    for _ in range(repeats):
        if before is not None:
            before()
        synchronize('gpu')
        start = time.perf_counter()
        call()
        synchronize('gpu')
        seconds.append(time.perf_counter() - start)
    return statistics.median(seconds)


def _boundary_problem(ball, ka, burton_miller):
    """(panels, k, (matrix, rhs, coefficients)) of the rigid ball under exp(-j k z) on the gpu."""
    import cupy as cp
    from open_sol.physics.acoustics import selftests_bem3d as cases
    from open_sol.physics.acoustics.bem3d import boundary_system
    panels = cases._ball_panels(ball, 'hard')
    k = ka / cases._RADIUS
    incident = cp.exp(-1j * k * cp.asarray(panels.centroid[:, 2]))
    flux = -1j * k * cp.asarray(panels.normal[:, 2]) * incident
    return panels, k, boundary_system(cp, panels, k, k * cases._C, cases._RHO, incident, flux,
                                      -1j / k if burton_miller else 0.0)


def _compare_solve(ball, name, ka, burton_miller) -> tuple:
    """Print the double against the mixed solve of one matrix; (panels, k, p, q) of the double one."""
    import cupy as cp
    from open_sol.model.selftest_helpers import max_relative_error
    from open_sol.physics.acoustics.bem3d import boundary_solution
    from open_sol.solvers.dense_lu import DenseLUSolver
    panels, k, (matrix, rhs, coefficients) = _boundary_problem(ball, ka, burton_miller)
    kept = cp.asnumpy(matrix)   # the double route factors the matrix in place
    repeats = KERNEL_REPEATS if panels.count <= ONE_SOLVE_PANELS else 1
    solutions, seconds, counters = {}, {}, {}
    for precision in ('mixed', 'double'):
        solver = DenseLUSolver(precision)

        def solve():
            solutions[precision] = solver.solve(matrix, rhs)

        seconds[precision] = _median_seconds(solve, repeats, before=lambda: matrix.set(kept))
        counters[precision] = solver.work_counters()
    mixed, double = counters['mixed'], counters['double']
    difference = max_relative_error(cp.asnumpy(solutions['mixed']), cp.asnumpy(solutions['double']))
    print(f"{panels.count} panels, {name}: double {seconds['double']:.4f} s   mixed {seconds['mixed']:.4f} s   "
          f"double / mixed {seconds['double'] / seconds['mixed']:.1f}")
    print(f"  per solve: double LU {double['factor_seconds'] / repeats:.4f} s, substitution "
          f"{double['solve_seconds'] / repeats:.4f} s; mixed LU {mixed['factor_seconds'] / repeats:.4f} s, refinement "
          f"{mixed['solve_seconds'] / repeats:.4f} s, {mixed['refinement_iterations'] / repeats:g} GMRES iterations")
    print(f"  largest relative difference {difference:.2e}; mixed: backward error "
          f"{mixed['worst_backward_error']:.2e}, residual before refinement {mixed['worst_unrefined_residual']:.2e}, "
          f"double fallbacks {mixed['double_fallbacks']}, without room {mixed['no_room_double_solves']}", flush=True)
    return panels, k, *boundary_solution(coefficients, solutions['double'])


def _warm_solvers(ball) -> None:
    """One dropped solve per route: compiles the kernels, loads cuSOLVER."""
    from open_sol.solvers.dense_lu import DenseLUSolver
    _, _, (matrix, rhs, _) = _boundary_problem(ball, 1.0, True)
    for precision in ('mixed', 'double'):   # mixed first: it leaves the matrix
        DenseLUSolver(precision).solve(matrix, rhs)


def _compare_fields(panels, k, pressure, flux):
    """Print field_values (float64) against element_field (float32) at the same random points around the ball."""
    import cupy as cp
    import numpy as np
    from open_sol.model.selftest_helpers import max_relative_error
    from open_sol.physics.acoustics.bem3d import field_values
    from open_sol.physics.acoustics.bem3d_field import element_field
    from open_sol.physics.acoustics.selftests_bem3d import _RADIUS
    rng = np.random.default_rng(20261227)
    for count in KERNEL_POINTS:
        direction = rng.standard_normal((count, 3))
        direction /= np.linalg.norm(direction, axis=1)[:, None]
        points = _RADIUS * rng.uniform(1.02, 5.0, count)[:, None] * direction
        values, seconds = {}, {}
        for name, evaluate in (('float64', field_values), ('float32', element_field)):
            def call(function=evaluate, key=name, where=points, results=values):
                results[key] = function(cp, panels, k, where, pressure, flux)

            call()   # compiles the kernels: dropped
            seconds[name] = _median_seconds(call)
        difference = max_relative_error(cp.asnumpy(values['float32']), cp.asnumpy(values['float64']))
        print(f"{panels.count} panels, field at {count} points: float64 {1e3 * seconds['float64']:.2f} ms   float32 "
              f"{1e3 * seconds['float32']:.2f} ms   float64 / float32 {seconds['float64'] / seconds['float32']:.1f}   "
              f'largest relative difference {difference:.2e}', flush=True)


def compare_kernels(cell_counts):
    """Print both comparisons on curved balls of 48 cells^2 panels."""
    from open_sol.core.backend import gpu_available
    from open_sol.physics.acoustics.selftests_bem3d import _ball_surface
    if not gpu_available():
        raise SystemExit('--kernels compares device kernels: no CUDA device answers')
    _warm_solvers(_ball_surface(WARM_CELLS))
    for cells in cell_counts:
        ball = _ball_surface(cells)
        _compare_solve(ball, 'k a = pi, conventional equation', math.pi, False)
        _compare_fields(*_compare_solve(ball, 'k a = 1, Burton-Miller', 1.0, True))


def _pop_flag(flag) -> bool:
    if flag not in sys.argv:
        return False
    sys.argv.remove(flag)
    return True


def _run():
    kernels, large, double_field = (_pop_flag(flag) for flag in ('--kernels', '--large', '--double-field'))
    if kernels and not profiler_harness.CHECK_ONLY:
        compare_kernels(LARGE_CELLS if large else BALL_CELLS)
        return
    if double_field and not profiler_harness.CHECK_ONLY:   # a process-wide switch: never in the shared check process
        from open_sol.physics.acoustics.solver_bem3d import PressureAcousticsBEMPhysics3D
        PressureAcousticsBEMPhysics3D._double_field = True
    sizes = LARGE_SIZES if large else SPHERE_SIZES
    main('acoustic_bem_3d' + '_large' * large + '_double_field' * double_field, PARTS, __doc__,
         specs=lambda: {name: _spec(size) for name, size in sizes.items()},
         warmup_specs=lambda: {'warmup': _spec(SPHERE_SIZES['panels_2000'])},
         note='element field in float64' if double_field else '')


if __name__ == '__main__':
    _run()
