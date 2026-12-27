"""Profile the eigenfrequency study of em_fdfd_ez / em_fdfd_hz / em_fdfd_bor on the gpu backend with the shift-invert
factor on cuDSS: a silicon disk in a CPML box (ez, hz: the disk_resonator_eigenmodes template, 6 resonances) and a
silicon microdisk (bor, m = 15: the microdisk_bor_eigenmodes template, 4 resonances, 3 unknowns per cell). Runs
'<type>_small' (about 2e4 unknowns: ez, hz 2.0e4, bor 1.9e4), '<type>_medium' (1.0e5, bor 9.1e4), 'ez_triangles' and
'bor_triangles' (quadratic elements, about 6e4) and, with --large, '<type>_large' (4.0e5, bor 3.3e5). The eigen role is
on an arpack_shift_invert node with factorization cudss (Automatic: host SuperLU). Whole runs on the previous solver:
--automatic-solvers, or both in one report: --compare factorization=superlu,cudss,cudss_mixed. Estimated below 60 s
(SuperLU: about 60 s, most of it bor_medium); --large: minutes. --warmup runs the small models once first.
--kernels: no study; the eigen solve alone (one built model, its eigen solver replaced) with factorization superlu,
cudss and cudss_mixed on the same models. Per case one untimed solve on each
cuDSS factorization, then per factorization: seconds of the factorisation, of the eigs run with its resonance filter and
polish, of the whole search (their sum) and of the hook (+ host assembly), first row / this (search), operator
applications, resonances found and the largest relative difference of the complex omega (each resonance of the first
row against the nearest one found). cudss_mixed is complex64 at every size here (a model run factors in double below
arpack_shift_invert.MIXED_EIGEN_MIN_UNKNOWNS). --kernels --large adds the large models, bor without superlu.
Estimates, not measurements: cudss should pass superlu from about 5e4 unknowns (ez, hz) and 2e4 (bor, whose curl-curl
fill is larger); below, its plan and the per-application launches weigh more. cudss_mixed gains on the factorisation
only, so from about 1e5. Run from any folder:
python profiler_solver_em_fdfd_eigen.py [--large] [--runs NAME ...] [--no-cprofile]
    [--warmup] [--automatic-solvers | --compare factorization=superlu,cudss,cudss_mixed]
python profiler_solver_em_fdfd_eigen.py --kernels [--large]"""
import functools
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import profiler_harness  # noqa: E402
from profiler_em2d_parts import (  # noqa: E402
    FDFD_TENSOR, FDFD_TRIANGLES, STUDY_RUNNERS, TENSOR_READS, TRIANGLE_READS, parts)
from profiler_em_bor_fdtd_common import BOR_TENSOR_PARTS, take_flag  # noqa: E402
from profiler_harness import SOLVER_ROLE_PARTS, STUDY_PARTS, main  # noqa: E402

PHYSICS = 'em'   # physics name of both templates
TYPES = ('ez', 'hz', 'bor')
# uniform cell [m] per size: ez / hz (4 um / h + 30)^2 cells, bor (3 um / h + 15) (1.2 um / h + 15) cells of 3 unknowns
CELLS = {'small': {'ez': 4e-6 / 112, 'hz': 4e-6 / 112, 'bor': 30e-9},
         'medium': {'ez': 4e-6 / 286, 'hz': 4e-6 / 286, 'bor': 12e-9},
         'large': {'ez': 4e-6 / 602, 'hz': 4e-6 / 602, 'bor': 6e-9}}
TRIANGLE_SIZES = {'ez': 50e-9, 'bor': 40e-9}   # m, quadratic elements
FACTORIZATIONS = ('superlu', 'cudss', 'cudss_mixed')
SPLU_BOR_UNKNOWNS = 2e5   # above it --kernels skips superlu on bor (minutes, several GB of factor)


def _spec(kind, cell, triangles=False):
    """The disk (ez, hz) or microdisk (bor) template at the uniform cell / element size, gpu backend, cuDSS factor."""
    from open_sol.core.constants import TRIANGLE_MESH
    from open_sol.model.selftest_helpers import with_direct_node
    from open_sol.model.spec import MeshSpec, SolverDefaultsSpec
    from open_sol.physics.em.selftests_bor import microdisk_bor_eigenmodes_spec
    from open_sol.physics.em.selftests_eigenfrequency import disk_resonator_eigenmodes_spec
    spec = microdisk_bor_eigenmodes_spec() if kind == 'bor' else disk_resonator_eigenmodes_spec()
    if kind == 'hz':
        spec.physics_by_name(PHYSICS).type = 'em_fdfd_hz'
    spec.title = f'Profile: em_fdfd_{kind} resonances'
    spec.meshes = [MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=cell) if triangles
                   else MeshSpec(mode='uniform', dx=cell)]
    if triangles:
        spec.physics_by_name(PHYSICS).settings['discretization'] = 'quadratic'
    spec.solver_defaults = SolverDefaultsSpec(backend='gpu')
    return with_direct_node(spec, 'cudss', role='eigen')


def _specs(large):
    specs = {f'{kind}_{size}': _spec(kind, CELLS[size][kind])
             for size in ('small', 'medium') + (('large',) if large else ()) for kind in TYPES}
    specs.update({f'{kind}_triangles': _spec(kind, size, triangles=True) for kind, size in TRIANGLE_SIZES.items()})
    return specs


def _warmup_specs():
    """{run: ModelSpec} of --warmup: the small models (cuDSS load, the kernels of the device eigen search)."""
    return {f'{kind}_small': _spec(kind, CELLS['small'][kind]) for kind in TYPES}


# ---- --kernels: superlu, cudss and cudss_mixed on one built model ----
def _timed_solve(physics, factorization, n_resonances):
    """(EigenSolve, wall seconds) of the physics' eigen solve on a fresh solver of the factorization."""
    from open_sol.core.backend import synchronize
    from open_sol.solvers.arpack_shift_invert import ArpackShiftInvertSolver
    physics.eigen_solver = ArpackShiftInvertSolver(factorization=factorization, device_arnoldi=True)
    synchronize('gpu')
    start = time.perf_counter()
    solve = physics.solve_eigenfrequencies(n_resonances)
    synchronize('gpu')
    wall = time.perf_counter() - start
    if physics.eigen_solver.factorization != factorization:
        raise RuntimeError(f'asked for {factorization}, solved on {physics.eigen_solver.factorization}')
    return solve, wall


def _largest_difference(reference, found):
    """max over the reference omegas of |nearest found - reference| / |reference| (inf when nothing was found)."""
    return max(min((abs(value - expected) / abs(expected) for value in found), default=float('inf'))
               for expected in reference)


def _compare(label, spec):
    """Print one row per factorization of the model's eigen solve."""
    from open_sol.model.study import build_session, release_session
    session, failure = build_session(spec, lambda event: None)
    if failure is not None:
        raise RuntimeError(f'{label}: {failure.message}')
    try:
        session.runner.prepare()
        physics = session.runner.physics[PHYSICS]
        model_solver = physics.eigen_solver
        n_resonances = int(spec.study.settings['n_resonances'])
        try:
            for factorization in ('cudss', 'cudss_mixed'):   # untimed: kernel compiles, operator caches
                solve, _ = _timed_solve(physics, factorization, n_resonances)
            n_unknowns = int(solve.info['n_unknowns'])
            skip = label.startswith('bor') and n_unknowns > SPLU_BOR_UNKNOWNS
            print(f"\n{label}: {n_unknowns} unknowns, {n_resonances} resonances asked"
                  f"{' (superlu skipped)' if skip else ''}\n  {'s':<14}{'factor':>9}{'eigs':>9}{'search':>9}"
                  f"{'hook':>9}{'first / this':>14}{'applications':>14}{'found':>7}{'difference':>12}", flush=True)
            reference = first_seconds = None
            for factorization in FACTORIZATIONS[1:] if skip else FACTORIZATIONS:
                solve, wall = _timed_solve(physics, factorization, n_resonances)
                info, omegas = solve.info, [complex(resonance.omega) for resonance in solve.resonances]
                if reference is None:
                    if not omegas:
                        raise RuntimeError(f'{label}: {factorization} found no resonance to compare with')
                    reference, first_seconds = omegas, info['seconds']
                print(f"  {factorization:<14}{info['factor_seconds']:>9.3f}{info['eigen_seconds']:>9.3f}"
                      f"{info['seconds']:>9.3f}{wall:>9.3f}{first_seconds / info['seconds']:>14.2f}"
                      f"{info['operator_applications']:>14d}{len(omegas):>7d}"
                      f'{_largest_difference(reference, omegas):>12.1e}', flush=True)
        finally:
            physics.eigen_solver = model_solver
    finally:
        release_session(session=session)


def compare_kernels(large):
    """--kernels: every model on every factorization."""
    from open_sol.core.backend import gpu_available
    from open_sol.solvers.cudss_factor import cudss_available
    if not (gpu_available() and cudss_available()):
        raise SystemExit('--kernels compares cuDSS with SuperLU: it needs a CUDA device and nvmath-python')
    for label, spec in _specs(large).items():
        _compare(label, spec)


# the shared lists overlap (harmonic materials, eigen): each part once
PARTS = tuple(dict.fromkeys(
    STUDY_PARTS + SOLVER_ROLE_PARTS + STUDY_RUNNERS + TENSOR_READS + TRIANGLE_READS + FDFD_TENSOR + FDFD_TRIANGLES
    + BOR_TENSOR_PARTS
    + parts('em eigen', 'open_sol.physics.em.eigenfrequency', ('_filtered_candidates', 'squared_cayley_roots'))))

if __name__ == '__main__':
    use_large = take_flag('--large')
    if take_flag('--kernels') and not profiler_harness.CHECK_ONLY:
        compare_kernels(use_large)
    else:
        main('em_fdfd_eigen' + ('_large' if use_large else ''), PARTS, __doc__, case=None,
             specs=functools.partial(_specs, use_large), warmup_specs=_warmup_specs)
