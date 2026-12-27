"""Band-gap design of photonic crystals: the matrix model of all bands around the gap (new) against the gradients of the
two edge bands alone (usual), and that model on the GPU against the CPU.

Climb. plane_wave.design_gap runs twice from the same start in the same trust region with the same true bands per trial;
only the model of the step differs: 'bands' keeps the bands around the gap at every k with their couplings, 'edges' the
eigenvalue gradients of the highest lower and the lowest upper band at their k. Cases: a triangular lattice of round
holes (2D, nz = 1, propagation in the plane, both polarisations, gap between bands 3 and 4) and a diamond lattice of
spheres (3D, fcc cell, gap between bands 2 and 3), eps 13 and 1, tied to the full symmetry of the lattice.
error: |actual - predicted| / predicted gain of the relative gap; actual is the gain of the true bands. The gaps are
those of the k_points used and of this grid: they compare the models, they are no result for a real structure.

Model alone. SpectralGapModel with random Hermitian derivatives: levels, one soft gap with its gradient, one best_step.
error: the largest difference of the levels at a random step inside the radius, relative to the middle of the gap,
against a host complex128 evaluation by plain sums; for best_step the difference of the gap reached to that of the CPU.

Tables: gap_design_climb (one row per trial), gap_design_summary, gap_design_model. --repeat counts for the last one:
a climb runs once after a warm-up of one trial."""
import warnings

import numpy as np

from _common import Report, argument_parser, max_relative_error, peak_device_bytes, timed_repeats

EPS_LOW, EPS_HIGH = 1.0, 13.0
PERIOD = 1e-6                           # lattice constant a [m]: the bands scale with it
METHODS = ('edges', 'bands')            # the usual one first
SHARE = 0.9                             # of the best gain of a case: how long each method takes to reach it
CELLS_2D, CELLS_3D, TRIALS = 64, 24, 30
QUICK_CELLS_2D, QUICK_CELLS_3D, QUICK_TRIALS = 24, 12, 6      # 3D: even, for the half cell of the diamond glide
SAMPLES = 4                             # points per cell and axis of the start density
# (Bloch vectors, bands, variables) of the model alone
MODEL_SIZES = ((8, 8, 1000), (20, 8, 32 ** 3), (20, 12, 32 ** 3))
QUICK_MODEL_SIZES = ((8, 8, 1000), (6, 8, 8000))
MODEL_RADIUS = 0.1

CLIMB_COLUMNS = (
    ('case', ''), ('model', ''), ('trial', ''), ('gap', '', '.5f'), ('predicted', '', '.2e'), ('actual', '', '.2e'),
    ('error', 'relative'), ('radius', 'rms', '.3g'), ('accepted', ''), ('seconds', 's'), ('derivatives', 's'),
    ('best_step', 's'), ('bands', 's'), ('elapsed', 's'))
SUMMARY_COLUMNS = (
    ('case', ''), ('cells', ''), ('variables', ''), ('k_points', ''), ('model', ''), ('start_gap', '', '.5f'),
    ('gap', '', '.5f'), ('trials', ''), ('accepted', ''), ('median_error', 'relative'), ('seconds', 's'),
    ('seconds_per_trial', 's'), ('trials_to_share', ''), ('seconds_to_share', 's'), ('stop', ''))
MODEL_COLUMNS = (
    ('k_points', ''), ('bands', ''), ('variables', ''), ('call', ''), ('backend', ''), ('error', 'relative'),
    ('seconds', 's'), ('warm_up', 's'), ('speed_up', 'x'), ('evaluations', ''), ('device_peak', 'bytes'))


# ---- cases ----
def sampled_density(lattice, shape, centres, radius, axes):
    """Share of every cell within `radius` of a point of centres + lattice (distances along the Cartesian `axes`), from
    SAMPLES points per resolved axis. Positions count from the centre of cell (0, 0, 0)."""
    samples = [SAMPLES if size > 1 else 1 for size in shape]
    positions = [((np.arange(size * count) + 0.5) / count - 0.5) / size for size, count in zip(shape, samples)]
    points = np.stack(np.meshgrid(*positions, indexing='ij'), axis=-1) @ lattice
    nearest = np.full(points.shape[:3], np.inf)
    images = [range(-1, 3) if size > 1 else (0,) for size in shape]
    for centre in centres:
        for image in np.stack(np.meshgrid(*images, indexing='ij'), axis=-1).reshape(-1, 3):
            offset = (points - centre - image @ lattice)[..., axes]
            nearest = np.minimum(nearest, np.sum(offset ** 2, axis=-1))
    inside = (nearest <= radius ** 2).astype(np.float64)
    blocks = [part for size, count in zip(shape, samples) for part in (size, count)]
    return inside.reshape(blocks).mean(axis=(1, 3, 5))


def path(corners, steps):
    """`steps` equal steps between each two neighbouring corners, every point once."""
    corners = np.asarray(corners, dtype=np.float64)
    points = [corners[:1]]
    for first, last in zip(corners[:-1], corners[1:]):
        points.append(first + (last - first) * (np.arange(1, steps + 1) / steps)[:, None])
    points = np.concatenate(points)
    _, order = np.unique(np.round(points, 9), axis=0, return_index=True)
    return points[np.sort(order)]


def holes_case(quick):
    """Triangular lattice of holes of radius 0.4 a: name, lattice, density, cell map, k_points, n_below."""
    from open_sol.plane_wave import symmetry_map
    n = QUICK_CELLS_2D if quick else CELLS_2D
    half, height = 0.5, 0.5 * np.sqrt(3.0)
    lattice = PERIOD * np.array([[height, half, 0.0], [height, -half, 0.0], [0.0, 0.0, 1.0]])
    shape = (n, n, 1)
    density = 1.0 - sampled_density(lattice, shape, [np.zeros(3)], 0.4 * PERIOD, [0, 1])
    sixth_turn = np.array([[half, -height, 0.0], [height, half, 0.0], [0.0, 0.0, 1.0]])
    ties = symmetry_map(lattice, shape, [sixth_turn, np.diag([1.0, -1.0, 1.0])])
    # Gamma, M, K, Gamma: b1 and b2 stand at 120 degrees
    corners = [(0, 0, 0), (0.5, 0, 0), (2 / 3, 1 / 3, 0), (0, 0, 0)]
    return 'triangular holes', lattice, density, ties, path(corners, 2 if quick else 5), 3


def diamond_case(quick):
    """Diamond lattice of spheres that just touch (0.22 a), origin at the inversion centre between two of them."""
    from open_sol.plane_wave import symmetry_map
    n = QUICK_CELLS_3D if quick else CELLS_3D
    lattice = 0.5 * PERIOD * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    shape = (n, n, n)
    atom = PERIOD / 8.0 * np.ones(3)
    density = sampled_density(lattice, shape, [atom, -atom], 0.22 * PERIOD, [0, 1, 2])
    # generators of Fd-3m about the inversion centre: inversion, cyclic change of the axes, x <-> y, and the half turn
    # (x, y, z) -> (a / 4 - x, a / 4 - y, z)
    operations = [-np.eye(3), np.eye(3)[[1, 2, 0]], np.eye(3)[[1, 0, 2]],
                  (np.diag([-1.0, -1.0, 1.0]), PERIOD / 4.0 * np.array([1.0, 1.0, 0.0]))]
    ties = symmetry_map(lattice, shape, operations)
    x, u, l, w, k = ((0, 0.5, 0.5), (0.25, 0.625, 0.625), (0.5, 0.5, 0.5), (0.25, 0.75, 0.5), (0.375, 0.75, 0.375))
    # X, U, L, Gamma, X, W, K
    return 'diamond spheres', lattice, density, ties, path([x, u, l, (0, 0, 0), x, w, k], 1 if quick else 3), 2


# ---- climb ----
def climb(case, method, trials, backend):
    """GapDesign of a case with one model."""
    from open_sol.plane_wave import design_gap
    _, lattice, density, ties, k_points, n_below = case
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='.*upper bound of the gap')     # said once in the notes
        return design_gap(lattice, density, EPS_LOW, EPS_HIGH, k_points, n_below, cell_map=ties, backend=backend,
                          model=method, max_iterations=trials)


def run_climbs(options):
    """The tables gap_design_climb and gap_design_summary."""
    trials = QUICK_TRIALS if options.quick else TRIALS
    report = Report('gap_design_climb', CLIMB_COLUMNS, options)
    rows, notes = [], []
    for make in (holes_case, diamond_case):
        case = make(options.quick)
        climb(case, METHODS[-1], 1, options.backend)      # warm-up: libraries, kernels, FFT plans
        designs = {method: climb(case, method, trials, options.backend) for method in METHODS}
        best = max(row['gap'] for design in designs.values() for row in design.history)
        for method, design in designs.items():
            elapsed, reached, errors, seconds = 0.0, None, [], []
            start = design.history[0]['gap']
            for row in design.history:
                elapsed += row['seconds']
                error = None
                if row['iteration']:
                    error = abs(row['actual'] - row['predicted']) / row['predicted']
                    errors.append(error)
                    seconds.append(row['seconds'])
                if reached is None and row['iteration'] and row['gap'] >= start + SHARE * (best - start):
                    reached = (row['iteration'], elapsed)
                report.add({'case': case[0], 'model': method, 'trial': row['iteration'], 'gap': row['gap'],
                            'predicted': row['predicted'], 'actual': row['actual'], 'error': error,
                            'radius': row['radius'], 'accepted': row['accepted'], 'seconds': row['seconds'],
                            'derivatives': row['seconds_model'], 'best_step': row['seconds_step'],
                            'bands': row['seconds_bands'], 'elapsed': elapsed})
            rows.append({'case': case[0], 'cells': int(np.prod(case[2].shape)), 'variables': int(case[3].max()) + 1,
                         'k_points': len(case[4]), 'model': method, 'start_gap': start,
                         'gap': design.gap['relative_gap'], 'trials': len(errors),
                         'accepted': sum(bool(row['accepted']) for row in design.history),
                         'median_error': float(np.median(errors)) if errors else None, 'seconds': design.seconds,
                         'seconds_per_trial': float(np.mean(seconds)) if seconds else None,
                         'trials_to_share': reached[0] if reached else None,
                         'seconds_to_share': reached[1] if reached else None, 'stop': design.stop_reasons[-1]})
            notes += [f'{case[0]}, {method}: {text}' for text in design.warnings
                      if 'upper bound of the gap' not in text]
    report.note('trial 0 is the start (its seconds: the bands of the start). elapsed: from there to the end of the '
                'trial, without the last solve from scratch.')
    for text in notes:
        report.note(text)
    report.finish()

    summary = Report('gap_design_summary', SUMMARY_COLUMNS, options)
    for row in rows:
        summary.add(row)
    summary.note(f'to_share: until {SHARE:.0%} of the gain of the better of the two climbs; - : not reached.')
    summary.note('gap: of the last design by a solve from scratch, over the k_points used (an upper bound of the gap '
                 'of the crystal).')
    summary.finish()


# ---- the model alone ----
def random_model_data(n_k, n_bands, n_variables):
    """(levels, packed derivatives complex64, n_below): half of the bands around 0.9, half around 1.1; entries of the
    size that moves a level by about a third of the radius along a gradient."""
    generator = np.random.default_rng(1)
    n_below = n_bands // 2
    levels = np.sort(np.concatenate([generator.uniform(0.8, 0.98, (n_k, n_below)),
                                     generator.uniform(1.02, 1.2, (n_k, n_bands - n_below))], axis=1), axis=1)
    rows, columns = np.triu_indices(n_bands)
    packed = np.empty((n_k, rows.size, n_variables), dtype=np.complex64)
    for part in (packed.real, packed.imag):
        part[...] = generator.standard_normal(packed.shape, dtype=np.float32)
    packed *= 0.25 / np.sqrt(n_variables)
    packed[:, rows == columns] = packed[:, rows == columns].real
    return levels, packed, n_below


def reference_levels(levels, packed, z):
    """Levels at z in complex128 by plain sums on the host."""
    n_k, n_bands = levels.shape
    rows, columns = np.triu_indices(n_bands)
    matrices = np.zeros((n_k, n_bands, n_bands), dtype=np.complex128)
    for index in range(n_k):
        pairs = packed[index].astype(np.complex128) @ z
        matrices[index, columns, rows] = pairs.conj()
        matrices[index, rows, columns] = pairs
        matrices[index] += np.diag(levels[index])
    return np.linalg.eigvalsh(matrices)


def time_model(report, options, data, backend, cpu_timings):
    """Rows of the three calls on one backend; cpu_timings {call: Timing} is filled on the CPU, which comes first."""
    from open_sol.core.backend import array_module
    from open_sol.core.spectral_gap import SpectralGapModel
    levels, packed, n_below = data
    n_k, n_bands, n_variables = *levels.shape, packed.shape[2]
    z = np.random.default_rng(2).standard_normal(n_variables)
    z *= MODEL_RADIUS / np.linalg.norm(z)
    limit = 2.0 * MODEL_RADIUS / np.sqrt(n_variables)       # twice the rms step: some variables end at a bound
    model = SpectralGapModel.from_packed(levels, array_module(backend).asarray(packed), n_below)
    levels_error = max_relative_error(model.levels(z), reference_levels(levels, packed, z), scale=model.scale)
    calls = (('levels', lambda: model.levels(z)), ('soft_gap', lambda: model.soft_gap(z, 1e-3)),
             ('best_step', lambda: model.best_step(MODEL_RADIUS, -limit, limit)))
    for name, call in calls:
        timing = timed_repeats(call, options.repeat, backend)
        if backend == 'cpu':
            cpu_timings[name] = timing
        error, evaluations = levels_error, None
        if name == 'best_step':
            evaluations = timing.result.evaluations
            error = None if backend == 'cpu' else abs(timing.result.gap - cpu_timings[name].result.gap)
        report.add({'k_points': n_k, 'bands': n_bands, 'variables': n_variables, 'call': name, 'backend': backend,
                    'error': error, 'seconds': timing.seconds, 'warm_up': timing.warm_up_seconds,
                    'speed_up': cpu_timings[name].seconds / timing.seconds, 'evaluations': evaluations,
                    'device_peak': peak_device_bytes(call, backend)})


def run_model(options):
    """The table gap_design_model: every call on the CPU and, with --backend gpu, on the GPU."""
    report = Report('gap_design_model', MODEL_COLUMNS, options)
    for size in QUICK_MODEL_SIZES if options.quick else MODEL_SIZES:
        data, cpu_timings = random_model_data(*size), {}
        for backend in ('cpu', 'gpu') if options.backend == 'gpu' else ('cpu',):
            time_model(report, options, data, backend, cpu_timings)
    report.note('levels and soft_gap: error of the levels (the derivatives are complex64, ~1e-7). best_step: '
                'difference of the gap reached on the GPU to that on the CPU (each stops within its own round-off).')
    report.note('best_step reads the gap and its gradient on the host once per evaluation: with few variables the GPU '
                'time is that of these reads and of the small eigenproblems.')
    report.finish()


def main(argv=None):
    options = argument_parser(__doc__).parse_args(argv)   # first: it checks the backend
    run_model(options)
    run_climbs(options)


if __name__ == '__main__':
    main()
