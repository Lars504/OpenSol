"""Profile the RCWA wavelength loop (open_sol.rcwa Stack.solve, host numpy) and compare its worker threads with the
serial loop. RCWA is a scripting API without a model or a selftest spec, so this script does not run under the harness
(only its output folder and repository path are used) and is no run_all_profilers command.

Cases (nh harmonics: dense complex 2 nh x 2 nh matrices; both input polarisations in every solve):
  1d_small    gold bars on a film, theta 10 deg, nh 11, 64 wavelengths: below the automatic threshold (no threads)
  1d_planar   the same at nh 41, phi 0: TE and TM apart, two nh x nh eigenproblems per wavelength
  1d_conical  the same, phi 30 deg: one 2 nh x 2 nh eigenproblem
  2d_121      a silicon slab with round holes, nh ~121, 32 wavelengths (its layer is the same at every wavelength)
  2d_225      the same at nh ~225; only with --large
Default: workers=1, the exclusive time of the phases: Fourier matrices (raster, transforms and their inversions), eig,
inverses (of W, V and the interfaces), star products (interfaces, propagation, Redheffer products), mode matrices
(P, Q, V) and the rest. By estimate about 40 s in all, most of it 2d_121; --large some minutes more.
--kernels: the wall time of the previous loop (one wavelength after the other, every layer transformed anew, the BLAS
threads as they are) against workers=1 (constant layers transformed once), the same with one BLAS thread, the parallel
loop at several worker counts (--workers, default 2, 4, half and all of the logical cores) and the automatic choice:
time, speed-up over the previous loop, threads used, largest relative difference from the previous loop's outputs and
whether the bits are those of the loop with one BLAS thread (2d: also where the layer transformed before the threads
start, on the BLAS threads as they are, comes out with the same bits). By estimate 2 - 4 minutes without --large.
By the estimates of rcwa/workers.py threads pay from about 2e7 flops per wavelength (nh ~20 with one grating layer).

Written to out/rcwa[_kernels][_large]/report.txt and results.json. Run from any folder:
python profiler_solver_rcwa.py [--kernels [--workers N ...]] [--large] [--cases SUBSTRING ...] [--wavelengths N]
[--repeat N]"""
import argparse
import contextlib
import json
import os
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import profiler_harness  # noqa: E402  (repository path, output root)

FOURIER, EIG, INVERSES, STAR, MODES, REST = PHASES = (
    'Fourier matrices', 'eig', 'inverses', 'star products', 'mode matrices', 'rest')
OUTPUTS = ('kx', 'ky', 'kz_r', 'kz_t', 'e_r', 'h_r', 'e_t', 'h_t', 'amplitudes_r', 'amplitudes_t', 'incident_flux')
PREVIOUS, SERIAL, ONE_BLAS_THREAD, AUTOMATIC = 'previous loop', 'workers=1', 'workers=1, 1 BLAS thread', 'automatic'


@dataclass(frozen=True)
class Case:
    name: str
    dimensions: int
    harmonics: int
    phi_deg: float
    wavelengths: int
    large: bool = False


CASES = (Case('1d_small', 1, 11, 0.0, 64), Case('1d_planar', 1, 41, 0.0, 64), Case('1d_conical', 1, 41, 30.0, 64),
         Case('2d_121', 2, 121, 25.0, 32), Case('2d_225', 2, 225, 25.0, 32, large=True))


def _problem(case, n_wavelengths):
    """(stack, wavelengths [m], solve keywords) of a case."""
    import numpy as np
    from open_sol import rcwa
    if case.dimensions == 1:
        stack = rcwa.Stack(600e-9, superstrate=1.0, substrate='silica')
        stack.add_pattern(80e-9, 1.0, [rcwa.Bar(0.0, 280e-9, 'gold')])
        stack.add_layer(150e-9, 'silicon')
        wavelengths = np.linspace(0.93e-6, 1.61e-6, n_wavelengths)
        theta = 10.0
    else:
        stack = rcwa.Stack((700e-9, 700e-9), superstrate=1.0, substrate='silica')
        stack.add_pattern(220e-9, 'silicon', [rcwa.Circle((0.0, 0.0), 180e-9, 1.0)])
        wavelengths = np.linspace(1.23e-6, 1.67e-6, n_wavelengths)
        theta = 8.0
    return stack, wavelengths, {'theta_deg': theta, 'phi_deg': case.phi_deg, 'harmonics': case.harmonics}


class _PhaseClock:
    """Exclusive seconds and calls per phase of the calling thread: one clock that each wrapped function switches to its
    phase and back."""

    def __init__(self):
        self.seconds, self.calls = dict.fromkeys(PHASES, 0.0), dict.fromkeys(PHASES, 0)
        self.phase, self.mark = REST, time.perf_counter()

    def _switch(self, phase):
        now = time.perf_counter()
        self.seconds[self.phase] += now - self.mark
        self.phase, self.mark = phase, now

    def wrap(self, function, phase):
        def timed(*args, **kwargs):
            outer = self.phase
            if outer == FOURIER:   # its own inversions stay with it
                return function(*args, **kwargs)
            self.calls[phase] += 1
            self._switch(phase)
            try:
                return function(*args, **kwargs)
            finally:
                self._switch(outer)
        return timed

    def stop(self):
        self._switch(REST)


@contextlib.contextmanager
def _phase_timers():
    """_PhaseClock over the solver's functions for the duration (one thread: workers=1 only)."""
    import numpy as np
    from open_sol.rcwa import smatrix
    from open_sol.rcwa.stack import Stack
    targets = ((Stack, '_media', FOURIER), (Stack, '_constant_layers', FOURIER), (np.linalg, 'eig', EIG),
               (np.linalg, 'inv', INVERSES), (smatrix, 'interface', STAR), (smatrix, 'star', STAR),
               (smatrix, 'propagate_then', STAR), (smatrix, 'patterned_modes', MODES),
               (smatrix, 'uniform_modes', MODES))
    originals = [getattr(owner, name) for owner, name, _ in targets]
    clock = _PhaseClock()
    for (owner, name, phase), original in zip(targets, originals):
        setattr(owner, name, clock.wrap(original, phase))
    try:
        yield clock
    finally:
        clock.stop()
        for (owner, name, _), original in zip(targets, originals):
            setattr(owner, name, original)


def _phases_main(cases, options):
    """The default mode: (report lines, records) of the phase split at workers=1."""
    lines = [f'{"case":<11} {"nh":>4} {"wavelengths":>11} {"wall s":>8} {"ms/wavel.":>9}  '
             + ' '.join(f'{phase + " %":>19}' for phase in PHASES)]
    print(lines[0], flush=True)
    records = []
    for case in cases:
        stack, wavelengths, keywords = _problem(case, options.wavelengths or case.wavelengths)
        stack.solve(wavelengths[:2], workers=1, **keywords)   # first calls: library loads, thread pools
        best = None
        for _ in range(options.repeat):
            with _phase_timers() as clock:
                started = time.perf_counter()
                result = stack.solve(wavelengths, workers=1, **keywords)
                seconds = time.perf_counter() - started
            if best is None or seconds < best[0]:
                best = seconds, clock
        seconds, clock = best
        records.append({'case': case.name, 'harmonics': len(result.orders), 'wavelengths': len(wavelengths),
                        'seconds': seconds, 'phase_seconds': clock.seconds, 'phase_calls': clock.calls})
        lines.append(f'{case.name:<11} {len(result.orders):4d} {len(wavelengths):11d} {seconds:8.3f} '
                     f'{1e3 * seconds / len(wavelengths):9.2f}  '
                     + ' '.join(f'{100.0 * clock.seconds[phase] / seconds:19.1f}' for phase in PHASES))
        print(lines[-1], flush=True)
    return lines, records


def _forms(options):
    """[(label, workers keyword)] of the comparison, the reference first."""
    cores = os.cpu_count() or 1
    counts = options.workers or sorted({count for count in (2, 4, cores // 2, cores) if 2 <= count <= max(cores, 2)})
    return ([(PREVIOUS, 1), (SERIAL, 1), (ONE_BLAS_THREAD, 1)] + [(f'workers={count}', count) for count in counts]
            + [(AUTOMATIC, None)])


def _timed_solve(label, workers, problem, repeat):
    """(best seconds, threads used, result) of one form of the loop."""
    from open_sol.rcwa import stack as stack_module
    from open_sol.solvers.host_direct import limited_blas_threads
    stack, wavelengths, keywords = problem
    run_in_order, threads = stack_module.run_in_order, []

    def recorded(task, count, workers, automatic=False):
        threads.append(workers)
        return run_in_order(task, count, workers, automatic)
    stack_module.run_in_order = recorded
    stack_module._REUSE_CONSTANT_LAYERS = label != PREVIOUS
    try:
        with limited_blas_threads(1 if label == ONE_BLAS_THREAD else 0):   # 0: left as they are
            best = None
            for _ in range(repeat):
                started = time.perf_counter()
                result = stack.solve(wavelengths, workers=workers, **keywords)
                seconds = time.perf_counter() - started
                best = seconds if best is None else min(best, seconds)
    finally:
        stack_module.run_in_order = run_in_order
        stack_module._REUSE_CONSTANT_LAYERS = True
    return best, threads[-1], result


def _difference(result, reference):
    """(largest over OUTPUTS of max |a - b| / max |b|, its output name)."""
    import numpy as np
    differences = {}
    for name in OUTPUTS:
        values, expected = getattr(result, name), getattr(reference, name)
        scale = float(np.max(np.abs(expected)))
        differences[name] = float(np.max(np.abs(values - expected))) / (scale if scale > 0.0 else 1.0)
    worst = max(differences, key=lambda name: np.nan_to_num(differences[name], nan=np.inf))
    return differences[worst], worst


def _kernels_main(cases, options):
    """--kernels: (report lines, records) of the previous loop against the forms of the present one."""
    import numpy as np
    lines, records = [], []

    def report(line):
        lines.append(line)
        print(line, flush=True)
    for case in cases:
        problem = _problem(case, options.wavelengths or case.wavelengths)
        stack, wavelengths, keywords = problem
        stack.solve(wavelengths[:2], workers=1, **keywords)   # first calls: library loads, thread pools
        stack.solve(wavelengths[:2], workers=2, **keywords)
        reference = one_thread = None
        for label, workers in _forms(options):
            seconds, threads, result = _timed_solve(label, workers, problem, options.repeat)
            if reference is None:
                reference = seconds, result
                report(f'\n{case.name}: {len(result.orders)} harmonics, {len(wavelengths)} wavelengths')
            if label == ONE_BLAS_THREAD:
                one_thread = result
            same_bits = None if one_thread is None else all(
                np.array_equal(getattr(result, name), getattr(one_thread, name)) for name in OUTPUTS)
            difference, worst = _difference(result, reference[1])
            records.append({'case': case.name, 'harmonics': len(result.orders), 'wavelengths': len(wavelengths),
                            'form': label, 'threads': threads, 'seconds': seconds,
                            'speed_up': reference[0] / seconds, 'relative_difference': difference,
                            'difference_in': worst, 'same_bits_as_one_blas_thread': same_bits})
            bits = '' if same_bits is None else f'  bits of 1 BLAS thread: {"same" if same_bits else "differ"}'
            report(f'  {label:<25} {threads:3d} threads {seconds:9.3f} s {reference[0] / seconds:7.2f} x faster  '
                   f'largest difference {difference:.1e} ({worst}){bits}')
    return lines, records


def _machine():
    """Interpreter, numpy, cores and BLAS pools of this process."""
    import numpy as np
    from threadpoolctl import threadpool_info
    return {'python': platform.python_version(), 'numpy': np.__version__, 'platform': platform.platform(),
            'logical_cores': os.cpu_count(),
            'thread_pools': [{key: pool.get(key) for key in ('internal_api', 'version', 'num_threads',
                                                             'threading_layer')} for pool in threadpool_info()]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--kernels', action='store_true', help='previous loop against the worker threads')
    parser.add_argument('--workers', type=int, nargs='+', help='--kernels: worker counts to run')
    parser.add_argument('--large', action='store_true', help='with 2d_225')
    parser.add_argument('--cases', nargs='+', metavar='SUBSTRING', help='only the cases whose name holds one of these')
    parser.add_argument('--wavelengths', type=int, help='wavelengths of every case')
    parser.add_argument('--repeat', type=int, default=1, help='runs of each form; the fastest is reported')
    options = parser.parse_args()
    if options.repeat < 1 or (options.wavelengths is not None and options.wavelengths < 2):
        parser.error('--repeat must be >= 1 and --wavelengths >= 2')
    if options.workers and (not options.kernels or min(options.workers) < 1):
        parser.error('--workers takes counts >= 1, with --kernels')
    cases = [case for case in CASES if (options.large or not case.large)
             and (not options.cases or any(text in case.name for text in options.cases))]
    if not cases:
        parser.error(f'no case matches; cases: {", ".join(case.name for case in CASES)} (2d_225 with --large)')
    machine = _machine()
    lines, records = (_kernels_main if options.kernels else _phases_main)(cases, options)
    folder = profiler_harness.OUT_ROOT / ('rcwa' + ('_kernels' if options.kernels else '')
                                          + ('_large' if options.large else ''))
    folder.mkdir(parents=True, exist_ok=True)
    text = '\n'.join([f'python {machine["python"]}, numpy {machine["numpy"]}, {machine["logical_cores"]} logical cores',
                      *(f'  {pool}' for pool in machine['thread_pools']), *lines])
    (folder / 'report.txt').write_text(text + '\n', encoding='utf-8')
    (folder / 'results.json').write_text(json.dumps({'machine': machine, 'records': records}, indent=1),
                                         encoding='utf-8')
    print(f'\nwritten to {folder}')


if __name__ == '__main__':
    main()
