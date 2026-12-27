"""Profile the frequency sweep of the monolithic acoustic-structure coupling (pressure_acoustics feature
structure_coupling) on the gpu: the piston-driven fluid-loaded layer of the selftests
pressure_acoustics_structure_coupling(_3d), widened and refined, at 10 frequencies from 12 to 20 kHz (P2; the 'linear'
role's automatic back end). Runs (coupled unknowns about): 'triangles_small' (8e3), 'triangles_large' (8e4),
'tetrahedra_small' (1.4e4), 'tetrahedra_large' (1.1e5). About 45 s by estimate; --runs picks some of them, --warmup
runs the small models first (kernel compiles, cuDSS load).
--kernels instead solves every frequency of the same built models on both routes of the coupling: the host matrix
summed and stacked per frequency (sparse sums, bmat) and factorised by factorize_host, which the pencil replaces on
cuDSS and which host SuperLU still takes, and the coupled pencil refactorised on the device. Per route the median ms
per frequency after the first of the inputs, the rhs, the matrix build, the factorisation, the solve and the
post-processing, the first frequency and the whole sweep alone, the ratios and the largest relative differences of
displacement, reaction product and pressure; then the wall of one whole api.run per route (mesh and build included).
--large adds 3e5 (triangles) and 2.3e5 (tetrahedra) unknowns. The pencil should start to pay from about 1e4 coupled
unknowns (an estimate: the host sums, bmat, the canonical copy and the symmetry check grow with the entries, the device
work they are replaced by stays below a millisecond there). Run from any folder:
python profiler_solver_acoustic_structure.py [--warmup] [--runs NAME ...] [--no-cprofile]
python profiler_solver_acoustic_structure.py --kernels [--large]"""
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import profiler_harness  # noqa: E402
from profiler_harness import SOLVER_ROLE_PARTS, STUDY_PARTS, main  # noqa: E402

N_FREQUENCIES, BAND = 10, (12.0e3, 20.0e3)   # Hz
# run: (tetrahedra, width across the layer [m] (3D: in y and z), element size [m]); the length is 0.15 m
MODELS = {'triangles_small': (False, 0.06, 2.5e-3), 'triangles_large': (False, 0.06, 0.8e-3),
          'tetrahedra_small': (True, 0.01, 2.5e-3), 'tetrahedra_large': (True, 0.03, 2.5e-3)}
LARGE_MODELS = {'triangles_xlarge': (False, 0.06, 0.4e-3), 'tetrahedra_xlarge': (True, 0.045, 2.5e-3)}


def _spec(tetrahedra, width, element):
    """The selftest's layer model at this width and element size over the N_FREQUENCIES of BAND on the gpu backend."""
    if tetrahedra:
        from open_sol.physics.acoustics.selftests_coupling3d import _harmonic_spec
        spec = _harmonic_spec()
        spec.domain.size_z = width
    else:
        from open_sol.physics.acoustics.selftests_coupling import _spec as planar_spec
        spec = planar_spec('planar')
    spec.domain.size_y = width
    for shape in spec.geometry:
        if shape.kind == 'point':
            shape.params.update({axis: 0.5 * width for axis in ('y', 'z') if axis in shape.params})
        else:
            shape.params.update({end: width for end in ('y1', 'z1') if end in shape.params})
    spec.meshes[0].dx = element
    low, high = BAND
    spec.study.settings['frequencies'] = [low + (high - low) * index / (N_FREQUENCIES - 1)
                                          for index in range(N_FREQUENCIES)]
    spec.solver_defaults.backend = 'gpu'
    return spec


def _specs():
    return {run: _spec(*model) for run, model in MODELS.items()}


def _warmup_specs():
    """{run: ModelSpec} of --warmup: both small models."""
    return {run: _spec(*model) for run, model in MODELS.items() if run.endswith('_small')}


COUPLING = 'open_sol.physics.acoustics.structure_coupling:StructureCoupling'
PENCIL = 'open_sol.physics.acoustics.coupled_pencil:CoupledPencil'
PHYSICS = 'open_sol.physics.acoustics.solver_harmonic_fem:AcousticHarmonicBase'
PARTS = STUDY_PARTS + SOLVER_ROLE_PARTS + tuple((f'{COUPLING}.{method}', f'coupling: {label}') for method, label in (
    ('bind', 'bind'), ('_frequency', '_frequency (the two sides\' pieces)'), ('_solid_parts', '_solid_parts'),
    ('_interface_matrix', '_interface_matrix (triangles)'), ('_coupling', '_coupling'),
    ('_right_hand_side', '_right_hand_side (rhs)'), ('_pencil_of', '_pencil_of (matrix build: the pencil, once)'),
    ('_host_matrix', '_host_matrix (matrix build: sums and bmat per frequency)'),
    ('_factorize_pencil', '_factorize_pencil (factorise)'), ('_factorize_matrix', '_factorize_matrix (factorise)'),
    ('_solve_factor', '_solve_factor (solve)'), ('_unpacked', '_unpacked (post-processing)'),
)) + (
    ('open_sol.physics.acoustics.structure_coupling3d:TetrahedronInterface._interface_matrix',
     'coupling: _interface_matrix (tetrahedra)'),
) + tuple((f'{PENCIL}.{method}', f'coupled pencil: {label}') for method, label in (
    ('__init__', '__init__ (union pattern, terms)'), ('attach', 'attach (upload, symmetry check, slots)'),
    ('extra_values', 'extra_values'), ('row_scale', 'row_scale'),
)) + tuple((f'{PHYSICS}.{method}', f'physics: {method}') for method in (
    'finalize', 'coupled_inputs', 'solve_frequency_response', 'publish_frequency_response', '_publish', '_record',
)) + (
    ('open_sol.physics.mechanics.solver_fem:SolidMechanicsFEMPhysics.harmonic_parts',
     'solid (triangles): harmonic_parts'),
    ('open_sol.physics.mechanics.solver_fem3d:SolidMechanicsFEMPhysics3D.harmonic_parts',
     'solid (tetrahedra): harmonic_parts'),
)


# ---- --kernels: both routes on one built model ----
PHASES = ('inputs', 'rhs', 'matrix build', 'factorise', 'solve', 'post-processing')


def _swept(coupling, omegas, pencil_route):
    """({phase: s per frequency}, [cache entry per frequency]) of the sweep on one route from a dropped factor."""
    from open_sol.core.backend import synchronize
    coupling.release()
    coupling._pencil_allowed = pencil_route
    seconds, entries = {phase: [] for phase in PHASES}, []

    def timed(phase, call):
        synchronize('gpu')
        start = time.perf_counter()
        value = call()
        synchronize('gpu')
        seconds[phase].append(time.perf_counter() - start)
        return value
    for omega in omegas:
        frequency = timed('inputs', lambda: coupling._frequency(omega))
        runtime = frequency.system.linear_solver
        if coupling._takes_pencil(runtime, frequency.n_unknowns) != pencil_route:
            raise RuntimeError(f"the back end '{runtime.back_end}' takes no pencil: --kernels needs cuDSS (nvmath)")
        timed('rhs', lambda: coupling._right_hand_side(frequency))
        if pencil_route:
            matrix = timed('matrix build', lambda: coupling._pencil_of(frequency, runtime))
            timed('factorise', lambda: coupling._factorize_pencil(frequency, runtime, matrix))
        else:
            matrix = timed('matrix build', lambda: coupling._host_matrix(frequency))
            timed('factorise', lambda: coupling._factorize_matrix(runtime, matrix))
        solution = timed('solve', lambda: coupling._solve_factor(frequency))
        entries.append(timed('post-processing', lambda: coupling._unpacked(frequency, solution)))
    coupling.release()
    return seconds, entries


def _print_row(name, previous, pencil):
    """One row of ms: previous route, pencil route, ratio."""
    print(f'  {name:<34}{1e3 * previous:>12.3f}{1e3 * pencil:>12.3f}{previous / pencil:>9.1f}x', flush=True)


def _compare_model(run, model):
    """Print one model's phase times on both routes and the differences of what the two physics receive."""
    import math

    import numpy as np
    from open_sol import build
    spec = _spec(*model)
    session = build(spec)
    solvers = session.runner.physics
    for solver in solvers.values():
        solver.reset_frequency_response()   # the acoustics binds the solid
    (coupling,) = [coupling for solver in solvers.values() for coupling in getattr(solver, 'structure_couplings', ())]
    omegas = [2.0 * math.pi * frequency for frequency in spec.study.settings['frequencies']]
    _swept(coupling, omegas[:2], True)   # compiles, the library load and the parts both routes share
    previous, previous_entries = _swept(coupling, omegas, False)
    pencil, pencil_entries = _swept(coupling, omegas, True)
    unknowns = coupling._frequency(omegas[0]).n_unknowns
    back_end = coupling.acoustics.system.linear_solver.back_end
    print(f"\n{run}: {unknowns} coupled unknowns, {back_end}, {len(omegas)} frequencies = {len(omegas)} factorisations "
          f"per route\n  {'ms per frequency (first dropped)':<34}{'host matrix':>12}{'pencil':>12}{'ratio':>10}")
    later = [{phase: statistics.median(seconds[phase][1:]) for phase in PHASES} for seconds in (previous, pencil)]
    for phase in PHASES:
        _print_row(phase, later[0][phase], later[1][phase])
    _print_row('one frequency', *(sum(phases.values()) for phases in later))
    _print_row('first frequency (plan, build)', *(sum(seconds[phase][0] for phase in PHASES)
                                                  for seconds in (previous, pencil)))
    _print_row('whole sweep', *(sum(sum(seconds[phase]) for phase in PHASES) for seconds in (previous, pencil)))
    read = {'displacement': lambda entry: entry['solid'][0], 'reaction product': lambda entry: entry['solid'][1],
            'pressure': lambda entry: entry['fluid']}
    print('  identical input, largest relative differences: ' + ', '.join(
        '{} {:.1e}'.format(name, max(np.abs(value(new) - value(old)).max() / np.abs(value(old)).max()
                                     for old, new in zip(previous_entries, pencil_entries)))
        for name, value in read.items()), flush=True)


def _compare_runs(run, model):
    """Print the wall of one api.run of the model per route (mesh, build and study included)."""
    from open_sol import api
    from open_sol.physics.acoustics.structure_coupling import StructureCoupling
    walls = []
    try:
        for pencil_route in (False, True):
            StructureCoupling._pencil_allowed = pencil_route
            start = time.perf_counter()
            api.run(_spec(*model), save_arrays=False)
            walls.append(time.perf_counter() - start)
    finally:
        StructureCoupling._pencil_allowed = True
    _print_row(f'{run}: api.run', *walls)


def compare_kernels(large):
    """--kernels: every model's sweep on both routes, then the whole runs."""
    models = {**MODELS, **(LARGE_MODELS if large else {})}
    for run, model in models.items():
        _compare_model(run, model)
    print(f"\n  {'ms, whole runs':<34}{'host matrix':>12}{'pencil':>12}{'ratio':>10}")
    for run, model in models.items():
        _compare_runs(run, model)


if __name__ == '__main__':
    if '--kernels' in sys.argv[1:] and not profiler_harness.CHECK_ONLY:
        compare_kernels('--large' in sys.argv[1:])
    else:
        main('acoustic_structure', PARTS, __doc__, case=None, specs=_specs, warmup_specs=_warmup_specs)
