"""Profile pressure_acoustics_bem_3d with the mixed dense solve (gpu, needs gmsh): the rigid spheres of
profiler_solver_acoustic_bem_3d.py on a dense_lu node of precision mixed (complex64 LU beside the complex128 matrix,
GMRES refinement; Automatic: double), about 1.9e3 and 6e3 panels (24 n^2 bytes: 0.09 and 0.9 GB), with --large instead
1.2e4 (3.5 GB). The same runs in double: that script; the solves alone on one matrix: its --kernels. Look for double
fallbacks in the role's counters before comparing the times. Estimated below 30 s. Run from any folder:
python profiler_solver_acoustic_bem_3d_mixed.py [--large] [--warmup] [--no-cprofile]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from profiler_em_bor_fdtd_common import take_flag  # noqa: E402
from profiler_harness import main  # noqa: E402
from profiler_solver_acoustic_bem_3d import LARGE_SIZES, PARTS, SPHERE_SIZES, _spec  # noqa: E402


def _mixed(size):
    """The sphere run of element `size` with its linear role on a mixed dense_lu node."""
    from open_sol.model.spec import SolverSpec
    spec = _spec(size)
    spec.solvers.append(SolverSpec('dense_mixed', 'dense_lu', {'precision': 'mixed'}))
    spec.physics[0].solvers['linear'] = 'dense_mixed'
    return spec


if __name__ == '__main__':
    LARGE = take_flag('--large')
    main('acoustic_bem_3d_mixed' + '_large' * LARGE, PARTS, __doc__,
         specs=lambda: {name: _mixed(size) for name, size in (LARGE_SIZES if LARGE else SPHERE_SIZES).items()},
         warmup_specs=lambda: {'warmup': _mixed(SPHERE_SIZES['panels_2000'])})
