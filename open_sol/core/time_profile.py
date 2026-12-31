"""Machine profile of the run-time estimate: microbenchmarks per backend, stored as
measured (size, seconds) curves in the user's cache folder and priced by log-log interpolation. Loading is GUI-thread
safe (json only); run_profile runs the benchmarks (gpu: on the GPU-owning thread)."""
import datetime
import hashlib
import importlib.util
import json
import math
import os
import platform
import time
from dataclasses import dataclass, field, replace

PROFILE_DIR_VARIABLE = 'OPEN_SOL_PROFILE_DIR'   # overrides the folder (default <repository>/time_profiles)
PROFILE_FOLDER = 'time_profiles'                # next to the open_sol package (git-ignored: machine-specific)
PROFILE_VERSION = 1
QUICK_SCALE = 0.1          # --quick: largest benchmark sizes x this (curves still span their decades)
CUDSS_DISTRIBUTIONS = ('nvidia-cudss-cu13', 'nvidia-cudss-cu12')   # cuDSS wheels nvmath loads (profile versions)
# block sizes of the dense inverse curves (time_estimate.BlockInverse): batched stacks 'block_inverse[_single]_<b>' over
# the batch, single matrices 'matrix_inverse[_single]' over the block size (line_block inverts per matrix above 128)
BLOCK_INVERSE_SIZES = (32, 64, 128)
MATRIX_INVERSE_SIZES = (128, 256, 512)
# cells per axis of the 2D 5-point cuDSS benchmarks (quick: all but the last); 16 and 32 hold the library's latency floor,
# which systems of a few hundred unknowns sit on; larger sizes extrapolate along the last slope, at least linear
CUDSS_AXES = (16, 32, 64, 128, 256, 512)
# host direct curves (SuperLU, PARDISO, MUMPS): host work, the same under either backend, so measured by the cpu profile
# only; the gpu profile takes them from the stored cpu file when loaded (with_host_curves)
HOST_DIRECT_CURVE_PREFIXES = ('host_lu_', 'host_solve_', 'pardiso_', 'mumps_')
# (dimensions, cells per axis, dtype, curve suffix) of the host PARDISO / MUMPS curves (where installed; quick: all but
# the last size): the SuperLU grids, complex 2D up to 512^2 (the 'auto' threshold, 1e5 unknowns, is above 256^2)
# and 3D up to 40^3
HOST_DIRECT_GRIDS = ((2, (64, 128, 256, 512), 'float64', ''), (2, (64, 128, 256, 512), 'complex128', '_complex'),
                     (3, (10, 15, 22, 30, 40), 'float64', ''), (3, (10, 15, 22, 30), 'complex128', '_complex'))
# (dimensions, cells per axis, dtype, curve suffix) of the host SuperLU curves (quick: the last 2D size left out, the
# last 3D ones timed once: 3D factors are extrapolated furthest): from 16^2 / 6^3, where small factors (a few hundred
# unknowns) sit on the call overhead, and complex 3D in place of a fixed complex / real ratio (2D measures 1.3-1.4,
# core.time_estimate.COMPLEX_LU_FACTOR is 4)
_QUICK_SINGLE_RUN_UNKNOWNS = 10_000   # quick: host factors from here on are timed once after the warm-up
SUPERLU_GRIDS = ((2, (16, 32, 64, 128, 256, 512), 'float64', ''), (2, (16, 32, 64, 128, 256), 'complex128', '_complex'),
                 (3, (6, 10, 15, 22, 30), 'float64', ''), (3, (6, 10, 15, 22), 'complex128', '_complex'))


# growth with the unknowns n beyond the last point of a host direct curve, (2D, 3D) exponents of the factor operations
# and of the stored factor (= the solve): nested dissection (PARDISO, MUMPS, SuperLU in 3D: n^1.5 / n^2, factor n log n
# / n^(4/3)), and counted on SuperLU's minimum degree factors of the 2D benchmark grids up to 512^2 (more fill)
_DISSECTION_GROWTH = {'factor': (1.5, 2.0), 'solve': (1.1, 4.0 / 3.0)}
_MINIMUM_DEGREE_GROWTH = {'factor': 1.6, 'solve': 1.17}   # 2D
# vectors solved together (solve_host_block; a block eigen search) of the '..._x<k>' solve curves, seconds per vector
BLOCK_SOLVE_VECTORS = (4, 16)


def _growth_exponent(name):
    """Exponent of the counted work of a host direct curve (HOST_DIRECT_CURVE_PREFIXES), None for the others."""
    if not name.startswith(HOST_DIRECT_CURVE_PREFIXES):
        return None
    kind, volume = 'solve' if '_solve_' in name else 'factor', '_3d' in name
    if name.startswith('host_') and not volume:
        return _MINIMUM_DEGREE_GROWTH[kind]
    return _DISSECTION_GROWTH[kind][volume]


def _extrapolated(low, high, exponent, size) -> float:
    """Seconds at a size beyond the last point: a n + b n^exponent, a, b >= 0, through the last two points (n, seconds)
    or, where no such law passes both, the nearer one of its two terms through the last. The rows' overhead and the
    counted work: a slope between two small or noisy points is never carried on."""
    (size_low, seconds_low), (size_high, seconds_high) = low, high
    ratio = size_low / size_high
    # seconds / seconds_high = (1 - share) x + share x^exponent, x = size / size_high; share from the lower point
    share = (ratio - seconds_low / seconds_high) / (ratio - ratio ** exponent)
    share = min(max(share, 0.0), 1.0)
    grown = size / size_high
    return seconds_high * ((1.0 - share) * grown + share * grown ** exponent)


@dataclass(frozen=True)
class MachineProfile:
    """Seconds of the op catalogue's primitives on one backend: curves {name: ((size, seconds), ...)} sorted by size,
    scalars {name: seconds} ('launch', 'sync', 'python_call'), what they were measured on, and the wall seconds each
    profiling task took (task_seconds {progress text: seconds}; compared on the next profile run). outdated: loaded
    although load_profile rejects it (other benchmark code / library versions; never stored)."""
    backend: str
    device: str
    date: str
    code_hash: str
    versions: dict
    curves: dict = field(default_factory=dict)
    scalars: dict = field(default_factory=dict)
    quick: bool = False
    task_seconds: dict = field(default_factory=dict)
    outdated: bool = False

    @property
    def key(self) -> str:
        return f'{self.backend}: {self.device}'

    def has(self, name) -> bool:
        return name in self.curves or name in self.scalars

    def scalar(self, name) -> float:
        if name not in self.scalars:
            raise KeyError(name)
        return float(self.scalars[name])

    def seconds(self, name, size) -> float:
        """Seconds at `size` on curve `name` by log-log interpolation; below the first point its seconds (latency), above
        the last the slope of the last segment (at least linear), of the host direct curves the counted growth of a
        factorisation (_extrapolated)."""
        if name not in self.curves:
            raise KeyError(name)
        points = self.curves[name]
        size = float(size)
        if size <= points[0][0]:
            return float(points[0][1])
        if len(points) == 1:
            return float(points[0][1]) * (size / points[0][0]) ** (_growth_exponent(name) or 1.0)
        for (size_low, seconds_low), (size_high, seconds_high) in zip(points, points[1:]):
            if size <= size_high:
                break
        slope = math.log(seconds_high / seconds_low) / math.log(size_high / size_low)
        if size > size_high:   # extrapolated from the last point, so the curve stays continuous there
            exponent = _growth_exponent(name)
            if exponent is not None:
                return _extrapolated(points[-2], points[-1], exponent, size)
            return seconds_high * (size / size_high) ** max(slope, 1.0)
        return seconds_low * (size / size_low) ** slope

    def seconds_per_vector(self, name, size, together=1.0) -> float:
        """Seconds of a host solve curve per vector when one call solves `together` of them: log-log between the curve
        and its '_x<k>' ones, the last one's beyond; the curve itself on a profile without them."""
        seconds, before = self.seconds(name, size), 1.0
        for vectors in BLOCK_SOLVE_VECTORS:
            if together <= before or not self.has(f'{name}_x{vectors}'):
                break
            share = math.log(min(together, vectors) / before) / math.log(vectors / before)
            seconds *= (self.seconds(f'{name}_x{vectors}', size) / seconds) ** share
            before = float(vectors)
        return seconds

    def record(self) -> dict:
        """{key, backend, date, quick, outdated} (check.json / summary.json; the run keeps no curves)."""
        return {'key': self.key, 'backend': self.backend, 'date': self.date, 'quick': self.quick,
                'outdated': self.outdated}

    def as_dict(self) -> dict:
        return {'version': PROFILE_VERSION, 'backend': self.backend, 'device': self.device, 'date': self.date,
                'code_hash': self.code_hash, 'versions': self.versions, 'quick': self.quick,
                'curves': {name: [list(point) for point in points] for name, points in self.curves.items()},
                'scalars': dict(self.scalars), 'task_seconds': dict(self.task_seconds)}


def profile_dir() -> str:
    package_parent = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.environ.get(PROFILE_DIR_VARIABLE) or os.path.join(package_parent, PROFILE_FOLDER)


def profile_path(backend) -> str:
    return os.path.join(profile_dir(), f'time_profile_{backend}.json')


# the code the curves time beside this module: the cuDSS curves run solvers.sparse_direct / cudss_factor, so a change
# there (host / device routes, refresh kernels, probes) outdates them too (any edit of those files does); the rules
# that are no benchmark (size, memory, fill, time: solvers.direct_estimates; solvers.diffusion_direct) live elsewhere
_TIMED_SOURCES = (os.path.join('..', 'solvers', 'sparse_direct.py'), os.path.join('..', 'solvers', 'cudss_factor.py'),
                  os.path.join('..', 'solvers', 'host_direct.py'),   # host_direct: the pardiso_* / mumps_* curves
                  'resonance.py')   # the resonance_fit curve (core.resonance.fit_benchmark)


_CODE_HASHES = {}        # {((path, mtime_ns, size) of every hashed source): hash}: one stat per call, not a re-read
_LIBRARY_VERSIONS = {}   # {backend: library_versions}: imported module versions cannot change within a process
_PROFILE_DATA = {}       # {path: ((path, mtime_ns, size), parsed profile file)} of load_profile (read-only data)


def _file_key(path) -> tuple:
    """(path, mtime_ns, size) of a file: the cache key of its content (OSError when it is missing)."""
    status = os.stat(path)
    return path, status.st_mtime_ns, status.st_size


def code_hash() -> str:
    """Hash of this module's source and of the solver sources its curves time (_TIMED_SOURCES): a changed benchmark or
    timed solver invalidates stored profiles (cached per process while the files' mtime / size hold)."""
    here = os.path.dirname(os.path.abspath(__file__))
    paths = (os.path.abspath(__file__), *(os.path.normpath(os.path.join(here, name)) for name in _TIMED_SOURCES))
    key = tuple(_file_key(path) for path in paths)
    cached = _CODE_HASHES.get(key)
    if cached is not None:
        return cached
    digest = hashlib.sha1()
    for path in paths:
        with open(path, 'rb') as source:
            digest.update(source.read())
    _CODE_HASHES.clear()
    _CODE_HASHES[key] = digest.hexdigest()[:12]
    return _CODE_HASHES[key]


def library_versions(backend) -> dict:
    """numpy / scipy versions + numba on the cpu (its twins run only there, 'fused_numba') / cupy, nvmath and the cuDSS
    wheel on the gpu (the cudss_* curves); no driver call; read once per process and backend (a copy returned)."""
    cached = _LIBRARY_VERSIONS.get(backend)
    if cached is not None:
        return dict(cached)
    import numpy
    versions = {'python': platform.python_version(), 'numpy': numpy.__version__}
    for name in ('scipy',) + (('cupy', 'nvmath') if backend == 'gpu' else ('numba',)):
        try:
            versions[name] = __import__(name).__version__
        except Exception:
            versions[name] = None
    if backend == 'gpu':
        versions['cudss'] = _cudss_wheel_version()
    else:
        versions['pydiso'] = _distribution_version('pydiso')   # pardiso_* / mumps_* curves (None: SuperLU pricing)
        versions['python-mumps'] = _distribution_version('python-mumps')
        if versions['python-mumps'] is not None:
            from ..solvers.host_direct import slow_mumps_blas   # an OpenBLAS installed since outdates its curves
            if slow_mumps_blas():
                versions['BLAS of MUMPS'] = 'reference'
    _LIBRARY_VERSIONS[backend] = dict(versions)
    return versions


def _distribution_version(name):
    """Version of an installed distribution (package metadata only, nothing imported), None without it."""
    from importlib import metadata
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _cudss_wheel_version():
    """Version of the installed nvidia-cudss wheel (package metadata only, nothing loaded), None without one."""
    from importlib import metadata
    for distribution in CUDSS_DISTRIBUTIONS:
        try:
            return f'{distribution} {metadata.version(distribution)}'
        except metadata.PackageNotFoundError:
            continue
    return None


def load_profile(backend):
    """(MachineProfile or None, reason): None when there is no file, it is unreadable, or its benchmark code / library
    versions differ from this installation (re-run `python -m open_sol profile`; the reason names the changed
    libraries, e.g. numba installed after the cpu profile)."""
    path = profile_path(backend)
    if not os.path.exists(path):
        return None, f'no machine profile for the {backend} backend'
    try:
        key = _file_key(path)
        kept_key, data = _PROFILE_DATA.get(path, (None, None))
        if kept_key != key:
            with open(path, encoding='utf-8') as handle:
                data = json.load(handle)
            _PROFILE_DATA[path] = (key, data)
        if data.get('version') != PROFILE_VERSION or data.get('code_hash') != code_hash():
            return None, f'the {backend} machine profile is out of date (measured by other benchmark code)'
        stored, installed = data.get('versions') or {}, library_versions(backend)
        if stored != installed:
            changed = ', '.join(f'{name} {stored.get(name)} -> {installed.get(name)}'
                                for name in sorted(set(stored) | set(installed)) if stored.get(name) != installed.get(name))
            return None, f'the {backend} machine profile is out of date (measured with other library versions: {changed})'
        return with_host_curves(profile_from_dict(data)), ''
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return None, f'the machine profile {path} is unreadable ({exc})'


def with_host_curves(profile):
    """A gpu profile with the host direct curves (HOST_DIRECT_CURVE_PREFIXES) of the stored cpu profile file added
    (measured there only; read whatever its code / versions, the cpu profile's own check judges them); a cpu profile,
    None, or no readable cpu file: unchanged (host direct items then not estimated)."""
    if profile is None or profile.backend != 'gpu':
        return profile
    path = profile_path('cpu')
    try:
        key = _file_key(path)
        kept_key, data = _PROFILE_DATA.get(path, (None, None))
        if kept_key != key:
            with open(path, encoding='utf-8') as handle:
                data = json.load(handle)
            _PROFILE_DATA[path] = (key, data)
        host = {name: tuple(tuple(point) for point in points) for name, points in (data.get('curves') or {}).items()
                if name.startswith(HOST_DIRECT_CURVE_PREFIXES)}
    except (OSError, ValueError, TypeError, AttributeError):
        return profile
    return replace(profile, curves={**profile.curves, **host}) if host else profile


def profile_from_dict(data) -> MachineProfile:
    """MachineProfile of an as_dict record (no version checks)."""
    return MachineProfile(data['backend'], data['device'], data['date'], data['code_hash'], data['versions'],
                          {name: tuple(tuple(point) for point in points) for name, points in data['curves'].items()},
                          dict(data['scalars']), bool(data.get('quick')), dict(data.get('task_seconds') or {}))


def _previous_task_seconds(backend):
    """({task: seconds}, 'date[, quick]') of the stored profile file, whatever its code / versions; ({}, '') without."""
    try:
        with open(profile_path(backend), encoding='utf-8') as handle:
            data = json.load(handle)
        return dict(data.get('task_seconds') or {}), f"{data.get('date')}{', quick' if data.get('quick') else ''}"
    except (OSError, ValueError, TypeError, AttributeError):
        return {}, ''


def _task_line(name, seconds, previous_seconds, previous_note=''):
    previous = '-' if previous_seconds is None else f'{previous_seconds:.3g} s'
    return f"{name}: {seconds:.3g} s (previous {previous}{f' on {previous_note}' if previous_note else ''})"


def save_profile(profile) -> str:
    os.makedirs(profile_dir(), exist_ok=True)
    path = profile_path(profile.backend)
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(profile.as_dict(), handle, indent=1)
    return path


# --- benchmarks ---------------------------------------------------------------------------------------------------

MAX_BATCH_CALLS = 1 << 16


def _best_seconds(run, synchronize, repeats=5, minimum_seconds=0.02):
    """Best seconds of one run() call: a doubling probe batch to minimum_seconds / 8 sizes the batch to last about
    minimum_seconds (no x4 jumps in wall time), then best of the probe and `repeats` - 1 such batches."""
    def batch_seconds(calls):
        start = time.perf_counter()
        for _ in range(calls):
            run()
        synchronize()
        return time.perf_counter() - start

    run()
    synchronize()
    calls = 1
    while True:
        elapsed = batch_seconds(calls)
        if elapsed >= minimum_seconds / 8 or calls >= MAX_BATCH_CALLS:
            break
        calls *= 2
    best = elapsed / calls
    batch_calls = min(max(math.ceil(minimum_seconds / max(best, 1e-12)), 1), MAX_BATCH_CALLS)
    for _ in range(repeats - 1):
        best = min(best, batch_seconds(batch_calls) / batch_calls)
    return best


def _sizes(smallest, largest):
    """Log-spaced sizes (x ~3.16) from smallest to largest, both included."""
    sizes, size = [], float(smallest)
    while size < largest * 0.99:
        sizes.append(int(size))
        size *= math.sqrt(10.0)
    return sizes + [int(largest)]


def _device_name(backend):
    if backend == 'cpu':
        return platform.processor() or platform.machine() or 'cpu'
    from .backend import cp
    properties = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    name = properties['name']
    return name.decode() if isinstance(name, bytes) else str(name)


def _fused_kernel(backend, xp, use_numba=False):
    """run(arrays) of the 5-array fused benchmark (3 read, 2 written) on the backend: cupy ElementwiseKernel, numpy
    expressions with temporaries (as the numpy twins), or a parallel numba loop."""
    if backend == 'gpu':
        kernel = xp.ElementwiseKernel('float32 a, float32 b, float32 c', 'float32 d, float32 e',
                                      'd = a * b + c; e = a - b * c', 'open_sol_profile_fused')
        return lambda a, b, c, d, e: kernel(a, b, c, d, e)
    if use_numba:
        import numba

        @numba.njit(parallel=True, cache=False)
        def fused(a, b, c, d, e):
            for index in numba.prange(a.size):
                d[index] = a[index] * b[index] + c[index]
                e[index] = a[index] - b[index] * c[index]
        return fused

    def fused_numpy(a, b, c, d, e):
        d[...] = a * b + c
        e[...] = a - b * c
    return fused_numpy


ARITHMETIC_STEPS = 512   # FMA pairs per element of the arithmetic benchmark (4 flops each: compute-bound, ~12 B moved)


def _arithmetic_kernel(xp):
    """run(a, b, out) of the gpu arithmetic benchmark: two dependent FMA chains of ARITHMETIC_STEPS per element, in the
    arrays' real type (bounded values: 0.25 is a fixed point)."""
    kernel = xp.ElementwiseKernel('T a, T b', 'T c', f'''
        T x = a, y = b;
        for (int step = 0; step < {ARITHMETIC_STEPS}; ++step) {{ x = x * y + a; y = y * x + b; }}
        c = x + y;''', 'open_sol_profile_arithmetic')
    return lambda a, b, out: kernel(a, b, out)


BESSEL_ARGUMENTS = (0.1, 50.0)   # k r range of the bessel benchmark: both branches (series below ~5, asymptotic above)


def _bessel_functions(backend):
    """run(z) of the bessel benchmark: J0, J1, Y0 and Y1 at z, one array each (as physics.acoustics.bem2d.hankel01)."""
    if backend == 'gpu':
        from cupyx.scipy import special
    else:
        from scipy import special

    def run(z):
        for function in (special.j0, special.y0, special.j1, special.y1):
            function(z)
    return run


def _device_csr_product(matrix):
    """vector -> A vector of the pcg gpu CSR kernel (the solvers' product, into one owned vector)."""
    from ..solvers.pcg import DeviceCsrProduct
    return DeviceCsrProduct(matrix)


def _laplacian(n_per_axis, dimensions, dtype):
    """Host scipy CSR of a shifted 2D 5-point / 3D 7-point Laplacian (complex: an imaginary shift, as Helmholtz)."""
    import numpy as np
    import scipy.sparse
    line = scipy.sparse.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n_per_axis, n_per_axis))
    identity = scipy.sparse.identity(n_per_axis)
    if dimensions == 2:
        operator = scipy.sparse.kron(line, identity) + scipy.sparse.kron(identity, line)
    else:
        operator = (scipy.sparse.kron(scipy.sparse.kron(line, identity), identity)
                    + scipy.sparse.kron(scipy.sparse.kron(identity, line), identity)
                    + scipy.sparse.kron(scipy.sparse.kron(identity, identity), line))
    shift = 0.1j if np.dtype(dtype).kind == 'c' else 0.1
    operator = operator + shift * scipy.sparse.identity(operator.shape[0])
    return operator.tocsr().astype(dtype)


def run_profile(backend, quick=False, progress=None, save=True) -> MachineProfile:
    """Measure the profile of the backend ('cpu' / 'gpu'; ~30 s, + ~10 s of cuDSS curves with nvmath, + ~10 s of curves
    for each of PARDISO and MUMPS that is installed; quick ~10 s, + ~10 s; the host direct curves on the cpu only:
    with_host_curves) and save it (save False: a self-test keeps the stored one); progress(text) per finished task with
    its wall seconds and those of the stored profile, then the totals."""
    import numpy as np
    from .backend import array_module, synchronize as backend_synchronize
    from .kernels import numba_available
    xp = array_module(backend)
    previous_task_seconds, previous_note = _previous_task_seconds(backend)
    task_seconds, running_task = {}, {}

    def synchronize():
        backend_synchronize(backend)

    def finish_task():
        if running_task:
            name, started = running_task.pop('name'), running_task.pop('started')
            task_seconds[name] = time.perf_counter() - started
            if progress is not None:
                progress(_task_line(name, task_seconds[name], previous_task_seconds.get(name)))

    def report(text):
        finish_task()
        running_task.update(name=text, started=time.perf_counter())

    scale = QUICK_SCALE if quick else 1.0
    curves, scalars = {}, {}
    largest = int((1e8 if backend == 'gpu' else 2e7) * scale)

    report('launch / sync latency')
    fused = _fused_kernel(backend, xp)
    tiny_arrays = [xp.zeros(1, dtype=np.float32) for _ in range(5)]
    launch = _best_seconds(lambda: fused(*tiny_arrays), lambda: None, minimum_seconds=0.05)
    launch_sync = _best_seconds(lambda: (fused(*tiny_arrays), synchronize()), lambda: None, minimum_seconds=0.05)
    scalars['launch'] = launch
    scalars['sync'] = max(launch_sync - launch, 0.0) if backend == 'gpu' else 0.0

    def call(a, b, c, d, e):
        return a
    scalars['python_call'] = _best_seconds(lambda: call(1, 2, 3, 4, 5), lambda: None, minimum_seconds=0.05)

    def fused_curve(kernel):
        points = []
        for elements in _sizes(1e3, largest):
            arrays = [xp.full(elements, 1.0 + index, dtype=np.float32) for index in range(5)]
            points.append((5.0 * 4 * elements, _best_seconds(lambda: kernel(*arrays), synchronize)))   # noqa: F821 (called before the del)
            del arrays
        return tuple(points)

    report('fused elementwise kernel')
    curves['fused'] = fused_curve(fused)
    if backend == 'cpu' and numba_available():
        report('fused elementwise kernel (numba)')
        try:
            curves['fused_numba'] = fused_curve(_fused_kernel(backend, xp, use_numba=True))
        except Exception:   # numba typing / compile failure: the engines fall back to numpy too
            pass

    if backend == 'gpu':   # arithmetic-bound kernels (Elementwise.flops): float64 runs at 1/32-1/64 rate on consumer GPUs
        arithmetic = _arithmetic_kernel(xp)
        for dtype, bits in ((np.float32, 32), (np.float64, 64)):
            report(f'float{bits} arithmetic')
            points = []
            for elements in _sizes(1e3, int(1e6 * scale)):
                a, b = xp.full(elements, 0.25, dtype=dtype), xp.full(elements, 0.25, dtype=dtype)
                out = xp.empty(elements, dtype=dtype)
                points.append((4.0 * ARITHMETIC_STEPS * elements,
                               _best_seconds(lambda: arithmetic(a, b, out), synchronize)))   # noqa: F821 (called before the del)
                del a, b, out
            curves[f'arith_float{bits}'] = tuple(points)

    report('Bessel functions')
    bessel = _bessel_functions(backend)
    points = []
    for elements in _sizes(1e3, int(2e6 * scale)):
        arguments = xp.linspace(*BESSEL_ARGUMENTS, elements, dtype=np.float64)
        points.append((float(elements), _best_seconds(lambda: bessel(arguments), synchronize, repeats=3)))   # noqa: F821 (called before the del)
        del arguments
    curves['bessel'] = tuple(points)

    report('dot')
    # gpu: solvers.pcg's multi-block vector_dot (a ReductionKernel runs on one block: ~8x slower at 1e6 values, so the
    # te.Reduction of other one-block reductions is underpriced by this curve); cpu: np.dot
    if backend == 'gpu':
        from ..solvers.pcg import device_vector_dot as dot
    else:
        dot = np.dot
    points = []
    for elements in _sizes(1e3, largest):
        a, b = xp.ones(elements, dtype=np.float64), xp.ones(elements, dtype=np.float64)
        points.append((2.0 * 8 * elements, _best_seconds(lambda: dot(a, b), synchronize)))   # noqa: F821 (called before the del)
        del a, b
    curves['dot'] = tuple(points)

    report('sparse matrix-vector product')
    from .backend import sparse_module
    sparse = sparse_module(backend)
    points = []
    for n_per_axis in (12, 26, 56, 120, 160) if not quick else (12, 26, 56):
        host = _laplacian(n_per_axis, 3, np.float64)
        matrix = sparse.csr_matrix(host) if backend == 'gpu' else host
        vector = xp.ones(host.shape[0], dtype=np.float64)
        rows, nnz = host.shape[0], host.nnz
        # gpu: the solvers' own CSR RawKernel (pcg / multigrid products), not cupyx's per-call descriptor setup
        product = _device_csr_product(matrix) if backend == 'gpu' else matrix.dot
        points.append((nnz * 12.0 + rows * 20.0, _best_seconds(lambda: product(vector), synchronize)))   # noqa: F821 (called before the del)
        del matrix, vector, host, product
    curves['spmv'] = tuple(points)

    if backend == 'gpu':
        report('host <-> device transfer')
        points = []
        for elements in _sizes(1e3, largest // 4):
            host = np.ones(elements, dtype=np.float32)
            device = xp.asarray(host)
            seconds = 0.5 * (_best_seconds(lambda: xp.asarray(host), synchronize)
                             + _best_seconds(lambda: device.get(), synchronize))
            points.append((4.0 * elements, seconds))
            del host, device
        curves['transfer'] = tuple(points)

    def gemm_curve(module, sync):
        points = []
        for batch in (1, 8, 64, 512) if not quick else (1, 16, 128):
            blocks = module.ones((batch, 64, 64), dtype=np.float64)
            points.append((2.0 * batch * 64 ** 3, _best_seconds(lambda: module.matmul(blocks, blocks), sync)))   # noqa: F821 (called before the del)
            del blocks
        return tuple(points)

    report('dense matrix products')
    curves['host_gemm'] = gemm_curve(np, lambda: None)
    curves['gemm'] = gemm_curve(xp, synchronize) if backend == 'gpu' else curves['host_gemm']
    # complex64 products of the mixed-precision block solvers (4 real products each: 8 n^3 real flops)
    points = []
    for batch in (1, 8, 64, 512) if not quick else (1, 16, 128):
        blocks = xp.ones((batch, 64, 64), dtype=np.complex64)
        points.append((8.0 * batch * 64 ** 3, _best_seconds(lambda: xp.matmul(blocks, blocks), synchronize)))   # noqa: F821 (called before the del)
        del blocks
    curves['gemm_single'] = tuple(points)

    def dominant_blocks(shape, dtype):
        """Diagonally dominant complex blocks (no pivot swaps: a well-conditioned line-block diagonal block)."""
        return xp.ones(shape, dtype=dtype) + shape[-1] * xp.eye(shape[-1], dtype=dtype)

    report('dense block inverses')
    for suffix, dtype in (('', np.complex128), ('_single', np.complex64)):
        for block in BLOCK_INVERSE_SIZES:   # one batched call (gpu: cuBLAS getrf / getri Batched), per batch size
            points = []
            for batch in (1, 8, 64) if not quick else (1, 16):
                blocks = dominant_blocks((batch, block, block), dtype)
                points.append((float(batch), _best_seconds(lambda: xp.linalg.inv(blocks), synchronize)))   # noqa: F821 (called before the del)
                del blocks
            curves[f'block_inverse{suffix}_{block}'] = tuple(points)
        points = []
        for block in MATRIX_INVERSE_SIZES[:2] if quick else MATRIX_INVERSE_SIZES:   # one matrix per call, per block size
            matrix = dominant_blocks((block, block), dtype)
            points.append((float(block), _best_seconds(lambda: xp.linalg.inv(matrix), synchronize)))   # noqa: F821 (called before the del)
            del matrix
        curves[f'matrix_inverse{suffix}'] = tuple(points)

    # a numpy expression into a fresh result, as host numpy code runs (a copy into a warm array ran ~14x faster than
    # what HostStream prices: temporaries pay allocation and first-touch page faults)
    report('host stream')
    points = []
    for elements in _sizes(1e3, int(2e7 * scale)):
        source = np.ones(elements)
        points.append((16.0 * elements, _best_seconds(lambda: np.multiply(source, 2.0), lambda: None)))   # noqa: F821 (called before the del)
        del source
    curves['host_stream'] = tuple(points)

    # host LAPACK QR / SVD at n ~ N / 3 runs well above the 64 x 64 host_gemm rate: the fit itself is timed (~2 s)
    report('resonance fit (host matrix pencils)')
    from .resonance import FIT_BENCHMARK_SAMPLES, fit_benchmark
    points = []
    for n_samples in FIT_BENCHMARK_SAMPLES[:-1] if quick else FIT_BENCHMARK_SAMPLES:
        fit = fit_benchmark(n_samples)
        points.append((float(n_samples), _best_seconds(fit, lambda: None, repeats=3)))
        del fit
    curves['resonance_fit'] = tuple(points)

    if backend == 'cpu':   # host direct curves: the gpu profile borrows them (with_host_curves)
        curves.update(_superlu_curves(quick, report))
        for library in ('pardiso', 'mumps'):
            curves.update(_host_direct_curves(library, quick, report))

    if backend == 'gpu' and importlib.util.find_spec('nvmath') is not None:   # = cudss_factor.cudss_available()
        curves.update(_cudss_curves(quick, report))
    finish_task()
    if progress is not None:
        progress(_task_line('total', sum(task_seconds.values()),
                            sum(previous_task_seconds.values()) if previous_task_seconds else None, previous_note))

    profile = MachineProfile(backend, _device_name(backend), datetime.date.today().isoformat(), code_hash(),
                             library_versions(backend), _monotone(curves), scalars, bool(quick), task_seconds)
    if save:
        save_profile(profile)
    return profile


def _block_solve_curves(name, unknowns, dtype, solve, points) -> None:
    """One more point of each '<name>_x<k>' curve (BLOCK_SOLVE_VECTORS) in points {curve: [(unknowns, seconds per
    vector)]}: solve of a Fortran-ordered (n, k) block."""
    import numpy as np
    for vectors in BLOCK_SOLVE_VECTORS:
        block = np.ones((int(unknowns), vectors), dtype=dtype, order='F')
        seconds = _best_seconds(lambda: solve(block), lambda: None, repeats=2)   # noqa: B023 (called at once)
        points.setdefault(f'{name}_x{vectors}', []).append((float(unknowns), seconds / vectors))


def _superlu_curves(quick, report) -> dict:
    """Host SuperLU curves (`sparse_direct._host_superlu`, the FDFD / diffusion options; solves by `superlu_solve`, its
    BLAS rule) on the shifted Laplacians, in the orders the runs take (2D minimum degree, 3D nested dissection):
    'host_lu_<d>d[_complex]', 'host_solve_...' and its _x<k> curves."""
    import numpy as np
    from ..solvers.sparse_direct import _host_superlu, grid_nested_dissection, superlu_solve, symmetric_permutation
    curves = {}
    for dimensions, axes, dtype, suffix in SUPERLU_GRIDS:
        report(f'host SuperLU {dimensions}D{suffix.replace("_", " ")}')
        lu_points, solve_points, block_points = [], [], {}
        for n_per_axis in axes[:-1] if quick and dimensions == 2 else axes:
            csc = _laplacian(n_per_axis, dimensions, dtype).tocsc()
            if dimensions == 3:
                csc = symmetric_permutation(csc, grid_nested_dissection((n_per_axis,) * 3))
            unknowns = csc.shape[0]
            kept = {}

            def factorize():
                kept['factor'] = _host_superlu(csc, pre_ordered=dimensions == 3)   # noqa: F821 (called before the del)
            # a warm-up call (first-call imports / allocations), then the best of 2
            repeats = 1 if quick and unknowns >= _QUICK_SINGLE_RUN_UNKNOWNS else 2
            lu_points.append((float(unknowns), _best_seconds(factorize, lambda: None, repeats=repeats,
                                                             minimum_seconds=0.0)))
            factor = kept['factor']
            rhs = np.ones(unknowns, dtype=dtype)
            solve_points.append((float(unknowns), _best_seconds(lambda: superlu_solve(factor, rhs), lambda: None,   # noqa: F821 (called before the del)
                                                                repeats=3)))
            _block_solve_curves(f'host_solve_{dimensions}d{suffix}', unknowns, dtype,
                                lambda block: superlu_solve(factor, block), block_points)   # noqa: F821
            del factor, csc
        curves[f'host_lu_{dimensions}d{suffix}'] = tuple(lu_points)
        curves[f'host_solve_{dimensions}d{suffix}'] = tuple(solve_points)
        curves.update({name: tuple(points) for name, points in block_points.items()})
    return curves


def _host_direct_curves(library, quick, report) -> dict:
    """Curves of a host direct library ('pardiso' / 'mumps') on the shifted Laplacians, called as the engines do
    (host_direct_factorization symmetric: its thread cap, probe and thread rule included):
    '<library>_analysis_<d>d[_complex]' (a new factor: analysis, factor, probe), '<library>_refactor_...' (new values on
    the kept analysis: a sweep's), '<library>_solve_...' and its _x<k> curves; {} where it is not
    installed or fails (pricing then keeps the SuperLU curves)."""
    import numpy as np
    from ..solvers.host_direct import LIBRARY_LABELS, host_direct_available, host_direct_factorization
    if not host_direct_available(library):
        return {}
    curves = {}
    try:
        for dimensions, axes, dtype, suffix in HOST_DIRECT_GRIDS:
            report(f'host {LIBRARY_LABELS[library]} {dimensions}D{suffix.replace("_", " ")}')
            real = np.dtype(dtype).kind != 'c'
            analysis_points, refactor_points, solve_points, block_points = [], [], [], {}
            for n_per_axis in axes[:-1] if quick else axes:
                csr = _laplacian(n_per_axis, dimensions, dtype)
                csr.sum_duplicates()
                shifted = csr * 1.001   # same pattern, new values
                unknowns = float(csr.shape[0])
                repeats = 1 if quick and unknowns >= _QUICK_SINGLE_RUN_UNKNOWNS else 3
                kept = {'factor': None, 'turn': 0}

                def analyse():
                    if kept['factor'] is not None:   # noqa: F821 (called before the del)
                        kept['factor'].release()   # noqa: F821
                    kept['factor'] = host_direct_factorization(csr, library, real=real, symmetric=True)   # noqa: F821
                analysis_points.append((unknowns, _best_seconds(analyse, lambda: None, repeats=repeats,
                                                                minimum_seconds=0.05)))

                def refactor():   # the warm-up call re-analyses once (thread rule), the timed ones reuse the analysis
                    kept['turn'] += 1   # noqa: F821
                    operator = shifted if kept['turn'] % 2 else csr   # noqa: F821
                    kept['factor'] = host_direct_factorization(   # noqa: F821
                        operator, library, previous=kept['factor'], real=real, symmetric=True)   # noqa: F821
                refactor_points.append((unknowns, _best_seconds(refactor, lambda: None, repeats=repeats,
                                                                minimum_seconds=0.05)))
                factor = kept['factor']
                rhs = np.ones(csr.shape[0], dtype=dtype)
                solve_points.append((unknowns, _best_seconds(lambda: factor.solve_host(rhs), lambda: None, repeats=3)))   # noqa: F821 (called before the del)
                _block_solve_curves(f'{library}_solve_{dimensions}d{suffix}', unknowns, dtype,
                                    lambda block: factor.solve_host_block(block), block_points)   # noqa: F821
                factor.release()
                del factor, csr, shifted, kept
            curves[f'{library}_analysis_{dimensions}d{suffix}'] = tuple(analysis_points)
            curves[f'{library}_refactor_{dimensions}d{suffix}'] = tuple(refactor_points)
            curves[f'{library}_solve_{dimensions}d{suffix}'] = tuple(solve_points)
            curves.update({name: tuple(points) for name, points in block_points.items()})
    except Exception:   # a failing library: none of its curves (SuperLU pricing), as the cuDSS curves
        return {}
    return curves


def _cudss_curves(quick, report) -> dict:
    """cuDSS 2D curves on complex symmetric 5-point Laplacians (+0.1j), called as the engines do
    (sparse_direct.cudss_factorization, symmetric): plan, refactorisation on the kept plan (host path, and the device
    path of SparseDirectSolver.factorize_pencil: '_device'), solve_host; {} on failure."""
    import numpy as np
    from ..solvers.sparse_direct import DevicePencil, SparseDirectSolver, cudss_factorization
    curves = {}
    try:
        for back_end, suffix in (('cudss', ''), ('cudss_mixed', '_mixed')):
            report(f"cuDSS 2D{' mixed' if suffix else ''}")
            plan_points, factor_points, device_points, solve_points = [], [], [], []
            pencil_solver = SparseDirectSolver(back_end, backend='gpu')
            for n_per_axis in CUDSS_AXES[:-1] if quick else CUDSS_AXES:
                host = _laplacian(n_per_axis, 2, np.complex128)
                host.sum_duplicates()   # canonical: the kept plan's pattern is the pencil's
                unknowns = float(host.shape[0])
                factor, plans = None, []
                # fresh factors re-plan: the first warms up (library load), the plan curve takes the best of 2 (double)
                for _ in range(2 if not suffix else 1):
                    if factor is not None:
                        factor.release()
                    factor = cudss_factorization(host, back_end, symmetric=True)
                    plans.append(factor.plan_seconds)
                if not suffix:
                    plan_points.append((unknowns, min(plans)))
                kept = {'factor': factor}

                def refactorize():
                    kept['factor'] = cudss_factorization(host, back_end, previous=kept['factor'], symmetric=True)
                factor_points.append((unknowns, _best_seconds(refactorize, lambda: None, repeats=2,
                                                              minimum_seconds=0.0)))
                # device path on the same plan: terms (Laplacian, identity) summed with (1, 0.1j) on the device
                identity = (np.repeat(np.arange(host.shape[0]), np.diff(host.indptr)) == host.indices).astype(np.float64)
                pencil = DevicePencil(host.indptr, host.indices, [host.data.real, identity], symmetric=True)

                def refactorize_device():
                    kept['factor'] = pencil_solver.factorize_pencil(pencil, (1.0, 0.1j), previous=kept['factor'])   # noqa: F821 (called before the del)
                device_points.append((unknowns, _best_seconds(refactorize_device, lambda: None, repeats=2,
                                                              minimum_seconds=0.0)))
                del pencil
                rhs = np.ones(host.shape[0], dtype=np.complex128)
                solve_points.append((unknowns, _best_seconds(lambda: kept['factor'].solve_host(rhs), lambda: None,
                                                             repeats=3)))
                kept['factor'].release()   # its device memory lies outside the cupy pool
            if plan_points:
                curves['cudss_plan_2d'] = tuple(plan_points)
            curves[f'cudss_factor_2d{suffix}'] = tuple(factor_points)
            curves[f'cudss_factor_2d_device{suffix}'] = tuple(device_points)
            curves[f'cudss_solve_2d{suffix}'] = tuple(solve_points)
    except Exception:   # cuDSS missing a library / out of device memory: its items stay not estimated
        return {}
    return curves


def _monotone(curves):
    """Curves with seconds made non-decreasing in size by clamping each point down to the next larger one (timer
    noise and one-off overheads only ever lengthen a measurement, so a slow small point never lifts the larger ones)."""
    result = {}
    for name, points in curves.items():
        fixed, running = [], math.inf
        for size, seconds in reversed(sorted(points)):
            running = max(min(running, float(seconds)), 1e-9)
            fixed.append((float(size), running))
        result[name] = tuple(reversed(fixed))
    return result


def profile_text(profile) -> str:
    """A few lines naming the device and headline numbers (launch, sync, stream bandwidth, gpu float32 / float64
    arithmetic rates)."""
    stream = profile.curves.get('fused', ())
    bandwidth = stream[-1][0] / stream[-1][1] / 1e9 if stream else float('nan')
    rates = ''.join(f', float{bits} {points[-1][0] / points[-1][1] / 1e9:.3g} GFLOP/s'
                    for bits in (32, 64) for points in (profile.curves.get(f'arith_float{bits}', ()),) if points)
    return (f'{profile.key} ({profile.date}{", quick" if profile.quick else ""}): launch '
            f"{profile.scalars.get('launch', 0.0) * 1e6:.3g} us, sync {profile.scalars.get('sync', 0.0) * 1e6:.3g} us, "
            f'fused-kernel bandwidth {bandwidth:.3g} GB/s{rates}')
