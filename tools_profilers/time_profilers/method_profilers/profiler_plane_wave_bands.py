"""Bands of lossless photonic crystals by plane waves (open_sol.plane_wave, new) against closed forms, much finer grids
and the present way, the em_fdfd_3d eigenfrequency study with Bloch faces.

Crystals: layers (eps 12 / 1, oblique propagation; the interfaces cut cells); a diamond lattice of spheres (eps 12 in
air, radius 0.25 a, the primitive fcc cell); a simple cubic lattice of spheres (eps 12 in air, radius 0.35 a), whose
cubic cell both methods can mesh.

error: largest |omega - reference| / reference over the k points and bands. The reference is the closed form (layers), a
much finer grid (diamond, cubic: it has an error of its own, see the notes) or, in the tables of the solver settings,
a tight solve on the same grid, so that only the error of the eigensolver is left.

Tables: plane_wave_layers and plane_wave_diamond (error and order against the grid, eps averaged over the cells or
sampled at their centres), plane_wave_speed (against em_fdfd_3d), plane_wave_options (precision, reuse_previous,
guard_vectors along a k path), plane_wave_tolerance (error against the residual), plane_wave_memory (memory_bytes
against the measured peak)."""
import math
import time
import tracemalloc
from unittest import mock

import numpy as np

from _common import Report, argument_parser, max_relative_error, peak_device_bytes, timed_repeats

PERIOD = 1e-6                       # a [m]; every lattice scales
EPS = 12.0                          # spheres and layers, in air
CUBIC = PERIOD * np.eye(3)
FCC = 0.5 * PERIOD * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
DIAMOND_RADIUS, CUBIC_RADIUS = 0.25, 0.35      # of a
LAYER_WIDTH, LAYER_START = 0.2371, 0.1234      # of a: on no cell face and at no sample point of the grids below

# k along b1, b2, b3. The layers and the cubic crystal take k without symmetry: no degenerate levels, of which a Krylov
# method finds the second copy only by round-off
LAYER_K, LAYER_BANDS = ((0.3, 0.2, 0.0),), 8
DIAMOND_K, DIAMOND_BANDS = ((0.5, 0.5, 0.5), (0.1, 0.35, 0.45)), 8
CUBIC_K, CUBIC_BANDS = ((0.35, 0.2, 0.1), (0.5, 0.15, 0.3), (0.1, 0.45, 0.25)), 6
PATH_CORNERS = ((0.0, 0.5, 0.5), (0.25, 0.5, 0.75), (0.5, 0.5, 0.5), (0.0, 0.0, 0.0), (0.375, 0.375, 0.75))
PATH_NAME = 'X - W - L - Gamma - K'

LAYER_SAMPLINGS = (1, 4, 64)        # points per cell across the layers; 1: the cell centre alone
DIAMOND_SAMPLINGS = (1, 4)
TIGHT_TOLERANCE = 1e-8              # closed form and references on the same grid: at most 5e-9 of omega
REFERENCE_TOLERANCE = 1e-6          # references on a finer grid: at most 5e-7 of omega, below their grid error
REFERENCE_GUARDS = 8                # guard vectors of the tight path solve, whose every k starts anew
TOLERANCES, QUICK_TOLERANCES = (1e-2, 1e-3, 2e-4, 1e-4, 1e-5, 1e-6), (1e-2, 2e-4, 1e-6)
OPTION_VARIANTS = ({}, {'reuse_previous': False}, {'precision': 'double'},
                   {'precision': 'double', 'reuse_previous': False}, {'guard_vectors': 4}, {'guard_vectors': 8},
                   {'guard_vectors': 8, 'reuse_previous': False})
MEMORY_VARIANTS = (('mixed', 2e-4), ('mixed', 1e-6), ('double', 1e-6))
LEVEL_ROUNDING = 5e-6               # relative float32 round-off of a level, on top of the bound of the residual

FDFD_EXTRA_RESONANCES = 2           # asked beyond the wanted bands (solve_fdfd)
FDFD_BUDGET = 300.0                 # seconds of one call: a size predicted above it is left out
FDFD_GROWTH = 6                     # a 3D sparse factor takes ~ unknowns^2 = (cells per axis)^6

# cells per axis. All sizes of one crystal but those of the memory table are multiples of 4: the centres of the spheres
# lie on cell corners in every grid, so the error falls smoothly. reference: the first that fits into the memory
SIZES = {
    ('gpu', False): {'layers': (32, 64, 128, 256, 512), 'diamond': (16, 24, 32, 48, 64), 'reference': (160, 128, 96),
                     'fdfd': (8, 12, 16, 24, 32), 'cubic': (8, 12, 16, 24, 32, 48, 64), 'path': 32, 'segment': 4,
                     'memory': (96, 88, 97)},
    ('gpu', True): {'layers': (32, 64, 128), 'diamond': (12, 16, 24, 32), 'reference': (64,),
                    'fdfd': (8, 12), 'cubic': (8, 12, 16, 24), 'path': 24, 'segment': 1, 'memory': (48, 47)},
    ('cpu', False): {'layers': (32, 64, 128, 256, 512), 'diamond': (12, 16, 24, 32), 'reference': (96, 64),
                     'fdfd': (8, 12, 16, 20), 'cubic': (8, 12, 16, 20, 32), 'path': 24, 'segment': 2,
                     'memory': (48, 44, 47)},
    ('cpu', True): {'layers': (32, 64, 128), 'diamond': (12, 16, 24), 'reference': (48,),
                    'fdfd': (8, 12), 'cubic': (8, 12, 16), 'path': 16, 'segment': 1, 'memory': (24, 23)}}

GRID_COLUMNS = (('eps_points', 'per cell and axis'), ('cells_per_axis', ''), ('error', 'max relative'), ('order', ''),
                ('second_order_reads', ''), ('seconds', 's'), ('warm_up', 's'), ('averaging', 's'),
                ('device_peak', 'bytes'), ('iterations', ''), ('converged', ''))
SPEED_COLUMNS = (('cells_per_axis', ''), ('method', ''), ('error', 'max relative'), ('seconds', 's'),
                 ('solve', 's'), ('warm_up', 's'), ('speed_up', 'x'), ('device_peak', 'bytes'), ('iterations', ''),
                 ('converged', ''), ('remark', ''))
OPTION_COLUMNS = (('precision', ''), ('tolerance', ''), ('reuse_previous', ''), ('guard_vectors', ''),
                  ('error', 'max relative'), ('wrong_levels', ''), ('max_residual', '', '.2e'),
                  ('error_by_residual_squared', '', '.3g'), ('seconds', 's'), ('warm_up', 's'), ('speed_up', 'x'),
                  ('device_peak', 'bytes'), ('iterations', ''), ('converged', ''))
MEMORY_COLUMNS = (('cells_per_axis', ''), ('largest_prime', ''), ('precision', ''), ('tolerance', ''),
                  ('estimate', 'bytes'), ('measured_peak', 'bytes'), ('estimate_error', '', '+.3f'),
                  ('measured_per_cell', 'B'), ('error', 'max relative'), ('seconds', 's'), ('iterations', ''),
                  ('converged', ''))
PRESENT, NEW = 'em_fdfd_3d (present)', 'plane waves (new)'


# ---- crystals ----
def layer_eps(x, y, z):
    return np.where((x / PERIOD - LAYER_START) % 1.0 < LAYER_WIDTH, EPS, 1.0)


def diamond_eps(x, y, z):
    """Spheres on the fcc sites and on those shifted by a / 4 (1, 1, 1)."""
    inside = np.zeros(np.shape(x), dtype=bool)
    for shift in (0.0, 0.25):
        # per axis: squared distance to the nearest site coordinate, of the whole and of the half periods
        squares = []
        for values in (x, y, z):
            offset = values / PERIOD - shift
            squares.append([np.square(part - np.rint(part)) for part in (offset, offset - 0.5)])
        (x0, x1), (y0, y1), (z0, z1) = squares
        nearest = np.minimum(np.minimum(x0 + y0 + z0, x0 + y1 + z1), np.minimum(x1 + y0 + z1, x1 + y1 + z0))
        inside |= nearest < DIAMOND_RADIUS ** 2
    return np.where(inside, EPS, 1.0)


def cubic_eps(x, y, z):
    """One sphere in the middle of the cube."""
    square = sum(np.square(values / PERIOD - 0.5) for values in (x, y, z))
    return np.where(square < CUBIC_RADIUS ** 2, EPS, 1.0)


def layer_crystal(cells, eps_points):
    from open_sol.plane_wave import PhotonicCrystal, averaged_inverse_eps
    return PhotonicCrystal(CUBIC, averaged_inverse_eps(CUBIC, (cells, 1, 1), layer_eps, (eps_points, 1, 1)))


def diamond_crystal(cells, eps_points=4):
    from open_sol.plane_wave import PhotonicCrystal, averaged_inverse_eps
    return PhotonicCrystal(FCC, averaged_inverse_eps(FCC, (cells,) * 3, diamond_eps, eps_points))


def cubic_crystal(cells, eps_points=4):
    from open_sol.plane_wave import PhotonicCrystal, averaged_inverse_eps
    return PhotonicCrystal(CUBIC, averaged_inverse_eps(CUBIC, (cells,) * 3, cubic_eps, eps_points))


def k_path(corners, steps):
    """`steps` points per segment and the last corner."""
    corners = np.array(corners, dtype=np.float64)
    fractions = np.arange(steps)[:, None] / steps
    return np.concatenate([start + fractions * (stop - start) for start, stop in zip(corners[:-1], corners[1:])]
                          + [corners[-1:]])


# ---- errors and references ----
def worst_error(omega, reference):
    """Largest relative error over k points and bands; a zero band of the reference must be exactly zero."""
    positive = reference > 0.0
    if np.any(omega[~positive] != 0.0):
        raise RuntimeError(f'a band that is zero at the zone centre came out as {omega[~positive].max():g} rad/s')
    return max_relative_error(omega[positive], reference[positive])


def wrong_levels(omega, reference, tolerance):
    """Levels farther from the reference than a converged residual allows: |lambda - nearest level| <= tolerance lambda,
    so half of it for omega. A level beyond that belongs to another band, one below it was missed."""
    allowed = 0.5 * tolerance * (1.0 + tolerance) + LEVEL_ROUNDING
    return int(np.count_nonzero(np.abs(omega - reference) > allowed * reference))


def fits(cells, n_bands, backend):
    """Whether bands on cells^3 fit into the free memory by plane_wave's own estimate."""
    from open_sol.core import gpu_memory
    from open_sol.plane_wave import memory_bytes
    from open_sol.plane_wave.operator import _room_bytes
    if backend == 'gpu':
        gpu_memory.release_all()
    room = _room_bytes(backend)
    return room is None or memory_bytes((cells,) * 3, n_bands, backend=backend) <= room


def fine_reference(name, make_crystal, sizes, k_points, n_bands, backend):
    """(omega (nk, n_bands), cells per axis) on the first of `sizes` that fits."""
    for cells in sizes:
        if fits(cells, n_bands, backend):
            break
    else:
        raise MemoryError(f'{name}: not even the smallest reference grid, {sizes[-1]} cells per axis, fits into the '
                          'free memory; --quick takes smaller ones')
    print(f'reference of {name}: {cells} cells per axis', flush=True)
    result = make_crystal(cells).bands(k_points, n_bands, backend=backend, tolerance=REFERENCE_TOLERANCE)
    if not result.converged.all():
        raise RuntimeError(f'the reference of {name} did not converge: {result.warnings}')
    return result.omega, cells


def ratio_order(coarse, fine, coarse_cells, fine_cells):
    """p of an error that falls as cells^-p; None when one of the errors is not positive."""
    if not (coarse > 0.0 and fine > 0.0):
        return None
    return math.log(coarse / fine) / math.log(fine_cells / coarse_cells)


# ---- table 1: grid ----
def grid_table(name, make_crystal, k_points, reference, reference_cells, sizes, samplings, tolerance, options):
    """Report of every sampling and grid; reference_cells None: a closed form. Returns the open report."""
    report = Report(name, GRID_COLUMNS, options)
    floor = 0.0 if reference_cells is None else reference_cells ** -2.0
    for eps_points in samplings:
        previous = None     # (cells, error)
        for cells in sizes:
            started = time.perf_counter()
            crystal = make_crystal(cells, eps_points)
            averaging = time.perf_counter() - started

            def solve():
                return crystal.bands(k_points, reference.shape[1], backend=options.backend, tolerance=tolerance)
            timing = timed_repeats(solve, options.repeat, options.backend)
            result = timing.result
            error = worst_error(result.omega, reference)
            order = second_order = None
            if previous is not None:
                order = ratio_order(previous[1], error, previous[0], cells)
                second_order = ratio_order(previous[0] ** -2.0 - floor, cells ** -2.0 - floor, previous[0], cells)
            report.add({'eps_points': eps_points, 'cells_per_axis': cells, 'error': error, 'order': order,
                        'second_order_reads': second_order, 'seconds': timing.seconds,
                        'warm_up': timing.warm_up_seconds, 'averaging': averaging,
                        'device_peak': peak_device_bytes(solve, options.backend),
                        'iterations': int(result.iterations.sum()), 'converged': bool(result.converged.all())})
            previous = (cells, error)
    report.note('eps_points 1: eps at the cell centre alone, no averaging. order: p of error ~ cells^-p from this row '
                'and the one before; second_order_reads: what an exactly second-order method would show there.')
    report.note(f'seconds: all {len(k_points)} k points, {reference.shape[1]} bands, tolerance {tolerance:g}. '
                'averaging: averaged_inverse_eps on the host, one call.')
    return report


def layer_table(sizes, options):
    from open_sol.core.constants import C0
    from open_sol.plane_wave.selftests import _layer_frequencies
    levels = [_layer_frequencies(LAYER_BANDS, (EPS, 1.0), LAYER_WIDTH, 2.0 * math.pi * k[0], 2.0 * math.pi * k[1])
              for k in LAYER_K]     # omega a / c0
    report = grid_table('plane_wave_layers', layer_crystal, LAYER_K, np.array(levels) * C0 / PERIOD, None, sizes,
                        LAYER_SAMPLINGS, TIGHT_TOLERANCE, options)
    report.note('Reference: the closed-form dispersion of the layers, both polarisations.')
    report.note('An interface parallel to the cell faces lies in one of only eps_points + 1 places per cell for the '
                'average: wrong by up to 1 / (2 eps_points) of a cell. That part is of first order; on curved or '
                'oblique interfaces it averages out between the cells.')
    report.finish()


def diamond_table(sizes, reference, reference_cells, options):
    from open_sol.plane_wave import DEFAULT_TOLERANCE
    report = grid_table('plane_wave_diamond', diamond_crystal, DIAMOND_K, reference, reference_cells, sizes,
                        DIAMOND_SAMPLINGS, DEFAULT_TOLERANCE, options)
    share = 1.0 / ((reference_cells / sizes[-1]) ** 2 - 1.0)    # of an error C h^2 read as C (h^2 - h_reference^2)
    report.note(f'Reference: {reference_cells} cells per axis, averaged with 4 points. At second order its own error '
                f'is about {share:.2g} x the averaged error of the last grid.')
    report.finish()


# ---- table 2: against em_fdfd_3d ----
def fdfd_spec(cells, k_point, wavelength, n_resonances, backend, eigen_node):
    """ModelSpec of the cubic crystal: one period, periodic faces with the Bloch vector, eigenfrequency study."""
    from open_sol.core.constants import FACES_3D
    from open_sol.model.schema import EIGENFREQUENCY_STUDY
    from open_sol.model.spec import (DomainSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                                     SolverDefaultsSpec, SolverSpec, StudySpec)
    settings = {f'bc_{face}': 'periodic' for face in FACES_3D}
    settings.update({f'bloch_k{axis}': 2.0 * math.pi / PERIOD * float(k) for axis, k in zip('xyz', k_point)})
    settings['wavelength'] = float(wavelength)
    centre = {f'c{axis}': 0.5 * PERIOD for axis in 'xyz'}
    solvers = [] if eigen_node is None else [SolverSpec('eigen', 'arpack_shift_invert', dict(eigen_node))]
    return ModelSpec(
        title='profiler: simple cubic crystal of spheres',
        domain=DomainSpec(size_x=PERIOD, size_y=PERIOD, size_z=PERIOD),
        geometry=[GeometrySpec('sphere', 'sphere', {**centre, 'r': CUBIC_RADIUS * PERIOD})],
        materials=[MaterialSpec('dielectric', properties={'eps_r': EPS}, selection=['sphere'])],
        physics=[PhysicsSpec('em', 'em_fdfd_3d', settings=settings, solvers={'eigen': 'eigen'} if solvers else {})],
        mesh=MeshSpec(mode='uniform', dx=PERIOD / cells),
        solvers=solvers,
        solver_defaults=SolverDefaultsSpec(backend=backend, subpixel_smoothing=True),
        study=StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': n_resonances}))


def run_device_peak(summary):
    """Peak device bytes of a gpu run with its cuDSS factors (outside the pool): of its build or its study, whichever is
    larger; None when neither was measured."""
    build = (summary.get('build') or {}).get('gpu_peak_bytes')
    study = (summary.get('run_memory') or {}).get('measured_bytes')
    factors = (summary.get('external_memory') or {}).get('measured_bytes') or 0
    return max((value for value in (build, None if study is None else study + factors) if value is not None),
               default=None)


def solve_fdfd(cells, k_points, reference, backend, eigen_node):
    """dict of omega (nk, n_bands), solve (seconds inside solve_eigenfrequencies), iterations (operator applications),
    converged and device_peak (bytes with the cuDSS factor) of one api.run per k point.

    The study returns the resonances nearest a target, ranked by |omega - target| out of those nearest under the map
    k_t^2 k^2 / (k^2 - k_t^2)^2, which treats k / k_t and k_t / k alike. With the target sqrt(w_1 w_n) both ends of the
    wanted bands rank equal there, and as it lies below their mean, w_1 is nearer to it than w_n: every level up to w_n
    comes before those above. FDFD_EXTRA_RESONANCES are for a band n + 1 that the grid error moves below band n."""
    from open_sol import api
    from open_sol.core.constants import C0
    from open_sol.physics.em3d.fdfd3d import FDFDPhysics3D
    n_bands = reference.shape[1]
    solve_eigenfrequencies = FDFDPhysics3D.solve_eigenfrequencies
    solves = []     # (seconds, EigenSolve) per k point

    def clocked(physics, n_resonances):   # returns host vectors, so the device has finished
        started = time.perf_counter()
        solve = solve_eigenfrequencies(physics, n_resonances)
        solves.append((time.perf_counter() - started, solve))
        return solve
    peaks = []
    with mock.patch.object(FDFDPhysics3D, 'solve_eigenfrequencies', clocked):
        for k_point, levels in zip(k_points, reference):
            wavelength = 2.0 * math.pi * C0 / math.sqrt(levels[0] * levels[-1])
            results = api.run(fdfd_spec(cells, k_point, wavelength, n_bands + FDFD_EXTRA_RESONANCES, backend,
                                        eigen_node), snapshots=False)
            try:
                if results.status != 'completed':
                    raise RuntimeError(f'the em_fdfd_3d run ended {results.status}')
                peaks.append(run_device_peak(results.summary()) if backend == 'gpu' else None)
            finally:
                results.close(copy_to_host=False)
    if len(solves) != len(k_points):
        raise RuntimeError(f'{len(solves)} calls of FDFDPhysics3D.solve_eigenfrequencies for {len(k_points)} k points: '
                           'the study no longer goes through it')
    omega, converged = np.full(reference.shape, np.nan), True
    for index, (_, solve) in enumerate(solves):
        found = np.sort([resonance.omega.real for resonance in solve.resonances])[:n_bands]
        omega[index, :len(found)] = found
        converged &= (len(found) == n_bands
                      and solve.info['eigenvalues_converged'] >= solve.info['eigenvalues_requested'])
    known = [peak for peak in peaks if peak is not None]
    return {'omega': omega, 'solve': sum(seconds for seconds, _ in solves), 'converged': bool(converged),
            'iterations': int(sum(solve.info['operator_applications'] for _, solve in solves)),
            'device_peak': max(known) if known else None}


def fdfd_row(cells, k_points, reference, options, eigen_node, first):
    """(row of the present way without its remark, None), or (None, reason) when it cannot take the size. The first size
    must run: its exception is an error of this script or of the solver, not a limit."""
    try:
        timing = timed_repeats(lambda: solve_fdfd(cells, k_points, reference, options.backend, eigen_node), 1,
                               options.backend)
    except Exception as error:
        if first:
            raise
        from open_sol.core import gpu_memory
        reason = f'{type(error).__name__}: {str(error).splitlines()[0] if str(error) else "no message"}'
        gpu_memory.drop_exception_frames(error)
    else:
        found = timing.result
        return {'error': max_relative_error(found['omega'], reference), 'seconds': timing.seconds,
                'warm_up': timing.warm_up_seconds, 'speed_up': 1.0,
                **{key: found[key] for key in ('solve', 'device_peak', 'iterations', 'converged')}}, None
    gpu_memory.release_all()   # after the except block: the exception no longer holds arrays
    return None, reason


def plane_wave_row(cells, k_points, reference, options, present_seconds):
    """Row of the new way without its remark: averaging and bands in one timed call."""
    def solve():
        return cubic_crystal(cells).bands(k_points, reference.shape[1], backend=options.backend)
    timing = timed_repeats(solve, options.repeat, options.backend)
    result = timing.result
    return {'error': worst_error(result.omega, reference), 'seconds': timing.seconds, 'solve': result.seconds,
            'warm_up': timing.warm_up_seconds,
            'speed_up': None if present_seconds is None else present_seconds / timing.seconds,
            'device_peak': peak_device_bytes(solve, options.backend), 'iterations': int(result.iterations.sum()),
            'converged': bool(result.converged.all())}


def speed_table(sizes, options):
    from open_sol.solvers.cudss_factor import cudss_available
    k_points = CUBIC_K[:2] if options.quick else CUBIC_K
    reference, reference_cells = fine_reference('the cubic crystal', cubic_crystal, sizes['reference'], k_points,
                                                CUBIC_BANDS, options.backend)
    report = Report('plane_wave_speed', SPEED_COLUMNS, options)
    fdfd_sizes, eigen_node = sizes['fdfd'], None
    if options.backend == 'gpu':
        if cudss_available():   # named, so that a refusal of cuDSS is an error and not a slow host factor
            eigen_node = {'factorization': 'cudss_mixed'}
        else:
            fdfd_sizes = SIZES['cpu', options.quick]['fdfd']
            report.note('nvmath-python is not installed: em_fdfd_3d factors on the host (SuperLU), at smaller sizes.')
    limit = None                # reason why the present way takes no larger size
    previous = None             # (cells, seconds) of its last size
    for cells in sorted({*fdfd_sizes, *sizes['cubic']}):
        present_seconds = None
        if cells in fdfd_sizes:
            predicted = 0.0 if previous is None else previous[1] * (cells / previous[0]) ** FDFD_GROWTH
            if limit is None and predicted > FDFD_BUDGET:
                limit = f'about {predicted:.0f} s per call predicted, over the {FDFD_BUDGET:g} s of this script'
            row = None
            if limit is None:
                row, limit = fdfd_row(cells, k_points, reference, options, eigen_node, first=previous is None)
            if row is None:
                row = dict.fromkeys(column[0] for column in SPEED_COLUMNS)
                report.note(f'{PRESENT}, {cells} cells per axis: {limit}')
            else:
                present_seconds = row['seconds']
                previous = (cells, present_seconds)
            report.add({**row, 'cells_per_axis': cells, 'method': PRESENT,
                        'remark': '' if limit is None else 'left out, see the notes'})
        if cells in sizes['cubic']:
            row = plane_wave_row(cells, k_points, reference, options, present_seconds)
            report.add({**row, 'cells_per_axis': cells, 'method': NEW, 'remark': ''})
    report.note(f'Reference: plane waves, {reference_cells} cells per axis, averaged. Both methods average eps in cut '
                f'cells. {len(k_points)} k points, {CUBIC_BANDS} bands.')
    report.note(f'seconds: {PRESENT} = one api.run per k point (validation, build, assembly, solve), best of one warm '
                f'call; {NEW} = averaging of eps and bands. solve: the part inside solve_eigenfrequencies (assembly, '
                'factor, Arnoldi), or inside PhotonicCrystal.bands. speed_up: seconds at the same grid; compare rows '
                'of the same error as well.')
    report.note(f'iterations: operator applications of the Arnoldi solver ({PRESENT}), block iterations ({NEW}), '
                'summed over the k points. device_peak of the present way includes the cuDSS factor (its own figures).')
    report.finish()


# ---- table 3: settings of the solver ----
def option_table(name, variants, crystal, k_points, reference, options):
    """Report of bands() with each dict of settings; speed_up against the first one. Returns the open report."""
    from open_sol.plane_wave import DEFAULT_TOLERANCE
    report = Report(name, OPTION_COLUMNS, options)
    first_seconds = None
    for variant in variants:
        settings = {'precision': 'mixed', 'tolerance': DEFAULT_TOLERANCE, 'reuse_previous': True, 'guard_vectors': 0,
                    **variant}

        def solve():
            return crystal.bands(k_points, reference.shape[1], backend=options.backend, **settings)
        timing = timed_repeats(solve, options.repeat, options.backend)
        result = timing.result
        first_seconds = timing.seconds if first_seconds is None else first_seconds
        error, residual = worst_error(result.omega, reference), float(result.residuals.max())
        report.add({**settings, 'error': error, 'max_residual': residual,
                    'wrong_levels': wrong_levels(result.omega, reference, settings['tolerance']),
                    'error_by_residual_squared': error / residual ** 2 if residual > 0.0 else None,
                    'seconds': timing.seconds, 'warm_up': timing.warm_up_seconds,
                    'speed_up': first_seconds / timing.seconds,
                    'device_peak': peak_device_bytes(solve, options.backend),
                    'iterations': int(result.iterations.sum()), 'converged': bool(result.converged.all())})
    report.note(f'Diamond crystal, {crystal.shape[0]} cells per axis, {len(k_points)} k points along {PATH_NAME}, '
                f'{reference.shape[1]} bands. Reference: the same grid, double, tolerance {TIGHT_TOLERANCE:g}, '
                f'{REFERENCE_GUARDS} guard vectors, every k started anew: the error is that of the eigensolver alone.')
    report.note('wrong_levels: (k, band) pairs farther from the reference than half the tolerance, which bounds the '
                'error of a converged pair: a band below them was missed. guard_vectors 0: a quarter of the bands, at '
                'least 2.')
    return report


def option_tables(sizes, options):
    crystal = diamond_crystal(sizes['path'])
    k_points = k_path(PATH_CORNERS, sizes['segment'])
    print(f'reference of the k path: {len(k_points)} k points', flush=True)
    tight = crystal.bands(k_points, DIAMOND_BANDS, backend=options.backend, precision='double',
                          tolerance=TIGHT_TOLERANCE, guard_vectors=REFERENCE_GUARDS, reuse_previous=False)
    if not tight.converged.all():
        raise RuntimeError(f'the reference of the k path did not converge: {tight.warnings}')
    option_table('plane_wave_options', OPTION_VARIANTS, crystal, k_points, tight.omega, options).finish()
    variants = [{'precision': precision, 'tolerance': tolerance} for precision in ('mixed', 'double')
                for tolerance in (QUICK_TOLERANCES if options.quick else TOLERANCES)]
    report = option_table('plane_wave_tolerance', variants, crystal, k_points, tight.omega, options)
    report.note('error_by_residual_squared = error / max_residual^2: where the error goes with the square of the '
                'residual, as the header of plane_wave/crystal.py says, it stays of one order down the tolerances; it '
                'grows once round-off or a missed band makes the error.')
    report.finish()


# ---- table 4: memory ----
def largest_prime_factor(number):
    largest, divisor = 1, 2
    while number > 1:
        while number % divisor == 0:
            largest, number = divisor, number // divisor
        divisor += 1
    return largest


def measured_peak_bytes(function, backend):
    """peak_device_bytes on the gpu; on the cpu the peak of the numpy arrays (tracemalloc)."""
    if backend == 'gpu':
        return peak_device_bytes(function, backend)
    tracemalloc.start()
    try:
        function()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def memory_table(sizes, reference, reference_cells, options):
    from open_sol.plane_wave import memory_bytes
    report = Report('plane_wave_memory', MEMORY_COLUMNS, options)
    for cells in sizes:
        if not fits(cells, DIAMOND_BANDS, options.backend):
            report.note(f'{cells} cells per axis are left out: they do not fit into the free memory.')
            continue
        crystal = diamond_crystal(cells)
        for precision, tolerance in MEMORY_VARIANTS:
            def solve():
                return crystal.bands(DIAMOND_K, DIAMOND_BANDS, backend=options.backend, precision=precision,
                                     tolerance=tolerance)
            timing = timed_repeats(solve, options.repeat, options.backend)
            estimate = memory_bytes(crystal.shape, DIAMOND_BANDS, precision=precision,
                                    components=len(crystal._tensor), backend=options.backend)
            measured = measured_peak_bytes(solve, options.backend)
            result = timing.result
            report.add({'cells_per_axis': cells, 'largest_prime': largest_prime_factor(cells), 'precision': precision,
                        'tolerance': tolerance, 'estimate': estimate, 'measured_peak': measured,
                        'estimate_error': estimate / measured - 1.0, 'measured_per_cell': measured / crystal.n_cells,
                        'error': worst_error(result.omega, reference), 'seconds': timing.seconds,
                        'iterations': int(result.iterations.sum()), 'converged': bool(result.converged.all())})
    report.note('estimate_error = estimate / measured - 1: below 0 the estimate is too low. measured_peak: the bytes '
                'the cupy pool holds at most (cached blocks and cuFFT work areas included); on the cpu the numpy '
                'arrays, without the work arrays of scipy.fft.')
    report.note("'mixed' at tolerance 2e-4 ends in float32 but for k points near the zone centre and then needs less "
                'than the estimate, which counts the float64 phase. Sizes with a prime factor above 7 need larger '
                'cuFFT work areas, which the estimate leaves out: compare measured_per_cell.')
    report.note(f'Diamond crystal; error against {reference_cells} cells per axis.')
    report.finish()


def main(argv=None):
    options = argument_parser(__doc__).parse_args(argv)
    sizes = SIZES[options.backend, options.quick]
    layer_table(sizes['layers'], options)
    reference, reference_cells = fine_reference('the diamond crystal', diamond_crystal, sizes['reference'], DIAMOND_K,
                                                DIAMOND_BANDS, options.backend)
    diamond_table(sizes['diamond'], reference, reference_cells, options)
    speed_table(sizes, options)
    option_tables(sizes, options)
    memory_table(sizes['memory'], reference, reference_cells, options)


if __name__ == '__main__':
    main()
