"""Band diagrams of em_fdfd_ez / _hz / _3d by bloch_band_sweep (full eigen solves at a few Bloch vectors, a small
projected problem at the others; new) against a full eigen solve at every Bloch vector (present).

Crystals: square lattice of round rods (eps 8.9, radius 0.2 a, 2D, both polarisations) and simple cubic lattice of
ellipsoids (3D). 'lossy': the dielectric has a loss tangent of 0.1, which makes the eigenproblem non-Hermitian. The
paths pass the zone centre in their middle (2D: M - Gamma - X - M, 3D: R - Gamma - X - M), where it is no end point that
the sweep solves in full anyway.

Present way: what a parameter sweep over bloch_kx does per value: a new boundary configuration, solver and eigen
runtime, the assembly, the eigen solve. Left out is the rest of the model build per value (validation, geometry,
painting of the materials) and the storing of results, so a real parameter sweep takes longer than shown. No plan of the
direct solver outlives a build, but the study keeps its fill-reducing ordering: both ways run in such a scope, a fresh
one per pass. The sweep keeps one solver and one assembly for all Bloch vectors.

error: |omega - reference| / |reference|. The reference is the present way itself, since the question is whether the
sweep reproduces it: error_full, the difference where both solved in full, is the noise of that reference. The
discretisation error is the same in both and not shown. Bands are matched by value, not by their number, so crossings
do no harm; a band without a partner is counted as missed and is not in the errors.

Tables: bloch_bands_sweep (accuracy and speed per crystal and grid), bloch_bands_tolerance (does the error follow the
residual squared, Hermitian, or the residual, lossy?), bloch_bands_modes_and_points (extra modes per full solve, density
of the path).

On the gpu the eigen solver factors with cuDSS (--factorization cudss_mixed: the automatic choice of em_fdfd_3d; an
em_fdfd_ez / _hz model takes it when its eigen solver node says so, else host SuperLU), on the cpu with SuperLU.
--repeat is 1 here unless given: one pass holds dozens of eigen solves."""
import contextlib
import gc
import math
from dataclasses import dataclass

import numpy as np

from _common import Report, argument_parser, timed_repeats
from tools_profilers.time_profilers import runners

PERIOD = 0.5e-6                     # a [m]
EPS = 8.9                           # rods and ellipsoids, in vacuum
ROD_RADIUS = 0.2                    # of a
# half axes / a. All different: a sphere has degenerate bands all along Gamma - X, of which a Krylov method finds the
# second copy only by round-off, so the reference itself would not be sure
ELLIPSOID = (0.36, 0.32, 0.28)
LOSS_TANGENT = 0.1                  # Im eps / Re eps of the lossy dielectric, at the target frequency
# target omega a / (2 pi c0). 2D: the six lowest bands, with omega = 0 at the zone centre. 3D: well above the ends of
# the lowest bands, which the static fields hide there (bloch_bands.py header)
TARGETS = {2: 0.5, 3: 0.6}
N_BANDS = 6
EXTRA_MODES = 4                     # modes beyond N_BANDS per full solve: the default of bloch_band_sweep for 6 bands
PATHS = {2: (((0.5, 0.5), (0.0, 0.0), (0.5, 0.0), (0.5, 0.5)), (3, 2, 2)),     # corners [2 pi / a], intervals per step
         3: (((0.5, 0.5, 0.5), (0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.5, 0.5, 0.0)), (2, 1, 1))}
PATH_STEPS, QUICK_PATH_STEPS = 8, 3               # 57 and 33 Bloch vectors; quick 22 and 13
STRIDES, QUICK_STRIDES = (2, 4, 8), (3,)          # coarser paths, divisors of the steps: every corner stays
TOLERANCES, QUICK_TOLERANCES = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6), (1e-2, 1e-4, 1e-6)
EXTRA_MODE_COUNTS, QUICK_EXTRA_MODE_COUNTS = (0, 2, 4, 8, 12), (0, 4, 12)
# cells per axis: (2D grids, the 3D grid; 3 unknowns per cell, periodic along all axes: much fill in the factor)
SIZES = {('gpu', False): ((64, 128, 256), 24), ('gpu', True): ((24, 40), 10),
         ('cpu', False): ((48, 96), 12), ('cpu', True): ((24, 32), 8)}
FACTORIZATIONS = ('cudss_mixed', 'cudss', 'superlu')

MATCH_TOLERANCE = 0.02              # relative distance in omega above which two values are not the same band
EDGE_MARGIN = 1e-3                  # of omega_t^2: bands this near to the edge of the wanted set may be swapped
FLOOR_MARGIN = 10.0                 # errors below this x the noise of the reference say nothing about the order
MIN_DECADE_BANDS = 5                # bands per decade of the residual that make a median

SWEEP_COLUMNS = (
    ('problem', ''), ('unknowns', ''), ('bloch_vectors', ''), ('full_solves', ''), ('basis_size', ''),
    ('every_k', 's'), ('every_k_assembly', 's'), ('sweep', 's'), ('sweep_full', 's'), ('sweep_reduced', 's'),
    ('speed_up', 'x'), ('error_max', 'relative'), ('error_median', 'relative'), ('error_full', 'relative'),
    ('missed', ''), ('unconverged', ''), ('warnings', ''))
TOLERANCE_COLUMNS = (
    ('problem', ''), ('tolerance', ''), ('full_solves', ''), ('basis_size', ''), ('sweep', 's'), ('speed_up', 'x'),
    ('residual_max', 'relative', '.2e'), ('error_max', 'relative'), ('error_median', 'relative'), ('missed', ''),
    ('unconverged', ''), ('warnings', ''))
SCAN_COLUMNS = (
    ('problem', ''), ('extra_modes', ''), ('bloch_vectors', ''), ('full_solves', ''), ('basis_size', ''),
    ('every_k', 's'), ('sweep', 's'), ('speed_up', 'x'), ('error_max', 'relative'), ('error_median', 'relative'),
    ('missed', ''), ('unconverged', ''), ('warnings', ''))


# ---- crystals ----
def zone_path(dimensions, steps):
    """(nk, d) Bloch vectors [rad/m] of PATHS: steps x its intervals per segment, corners exact."""
    corners, intervals = PATHS[dimensions]
    corners = np.array(corners)
    pieces = [start + (stop - start) * (np.arange(steps * count) / (steps * count))[:, None]
              for start, stop, count in zip(corners[:-1], corners[1:], intervals)]
    return 2.0 * math.pi / PERIOD * np.concatenate([*pieces, corners[-1:]])


class Crystal:
    """One period of a crystal on a uniform grid with its materials painted once; `solver(wave_vector)` is a new solver
    on them, which nothing of an earlier one can make faster."""

    def __init__(self, kind, cells, lossy, steps, options):
        """kind: 'ez', 'hz' (2D) or '3d'."""
        from open_sol.core.constants import C0, EPS0
        self.kind, self.cells, self.lossy, self.options = kind, cells, lossy, options
        self.dimensions = 3 if kind == '3d' else 2
        self.wavelength = PERIOD / TARGETS[self.dimensions]
        self.omega = 2.0 * math.pi * C0 / self.wavelength
        self.path = zone_path(self.dimensions, steps)
        self.unknowns = 3 * cells ** 3 if self.dimensions == 3 else cells ** 2
        shape = 'x'.join([str(cells)] * self.dimensions)
        self.label = f"{'em_fdfd_' + kind} {shape}{' lossy' if lossy else ''}"
        centres = (np.arange(cells) + 0.5) / cells - 0.5   # of a
        half_axes = ELLIPSOID if self.dimensions == 3 else (ROD_RADIUS,) * 2
        squares = [(axis / half_axis) ** 2
                   for axis, half_axis in zip(np.meshgrid(*[centres] * self.dimensions, indexing='ij'), half_axes)]
        inside = sum(squares) <= 1.0
        self.grid, self.materials, eps_names = self._empty_cell()
        for name in eps_names:
            self.materials.assign(name, inside, EPS)
        if lossy:   # eps - j sigma / (omega eps0), frozen at the target
            self.materials.assign('sigma_e', inside, LOSS_TANGENT * EPS * self.omega * EPS0)

    def _empty_cell(self):
        """(grid, MaterialGrid of vacuum, names of its permittivity arrays)."""
        from open_sol.core.material_grid import MaterialGrid
        backend, width = self.options.backend, PERIOD / self.cells
        if self.dimensions == 3:
            from open_sol.core.grid3d import Grid3D
            grid = Grid3D.uniform(PERIOD, PERIOD, PERIOD, width)
            materials = MaterialGrid(grid.nx, grid.ny, grid.nz, backend=backend)
            materials.add_properties({'eps_r': 1.0, 'mu_r': 1.0, 'sigma_e': 0.0})   # no eps_xx / eps_yy: isotropic
            names = ('eps_r',)
        else:
            from open_sol.core.grid import Grid2D
            from open_sol.physics.em.materials import register_em_arrays
            from open_sol.physics.em.placement import PERMITTIVITY_ARRAYS
            grid = Grid2D(PERIOD, PERIOD, width, verbose=False)
            materials = MaterialGrid(grid.nx, grid.ny, backend=backend)
            register_em_arrays(materials, self.kind)
            names = PERMITTIVITY_ARRAYS[self.kind]
        if materials.shape != (self.cells,) * self.dimensions:
            raise RuntimeError(f'{self.label}: the grid has {materials.shape} cells')
        return grid, materials, names

    def _eigen_solver(self):
        """The eigen runtime that a model build makes (solvers.definition._create_arpack), at its default tolerance
        (machine precision); no fallback to SuperLU, which would change what is timed."""
        from open_sol.solvers.arpack_shift_invert import MIXED_EIGEN_MIN_UNKNOWNS, ArpackShiftInvertSolver
        return ArpackShiftInvertSolver(factorization=self.options.factorization,
                                       mixed_min_unknowns=MIXED_EIGEN_MIN_UNKNOWNS,
                                       device_arnoldi=self.options.backend == 'gpu')

    def solver(self, wave_vector):
        """New FDFDPhysics / FDFDPhysics3D at the Bloch vector [rad/m], nothing assembled."""
        components = tuple(float(component) for component in wave_vector)
        width = PERIOD / self.cells
        if self.dimensions == 3:
            from open_sol.core.constants import FACES_3D
            from open_sol.core.domain3d import Domain3D
            from open_sol.physics.em3d.boundaries3d import BoundaryConfig3D
            from open_sol.physics.em3d.fdfd3d import FDFDPhysics3D
            config = BoundaryConfig3D(dict.fromkeys(FACES_3D, 'periodic'), bloch_k=components)
            domain = Domain3D(self.grid, self.materials, config, npml_sides=config.npml_sides, size_x=PERIOD,
                              size_y=PERIOD, size_z=PERIOD, uniform_dx=width)
            return FDFDPhysics3D(domain, wavelength=self.wavelength, eigen_solver=self._eigen_solver())
        from open_sol.core.domain import Domain
        from open_sol.physics.em.boundaries import BoundaryConfig
        from open_sol.physics.em.solvers.fdfd_2d import FDFDPhysics
        # as a model: 'bloch' faces where k != 0, else 'periodic' ones
        config = BoundaryConfig(*(('bloch' if component else 'periodic') for component in components for _ in range(2)))
        config.bloch_kx, config.bloch_ky = components
        domain = Domain(self.grid, self.materials, config, ox=0, oy=0, size_x=PERIOD, size_y=PERIOD, dx=width,
                        npml_sides=config.npml_sides)
        return FDFDPhysics(domain, self.kind, boundary_config=config, wavelength=self.wavelength,
                           eigen_solver=self._eigen_solver())

    def warm_up_path(self):
        """Three Bloch vectors that reach the code of a whole pass: LU at k != 0, LDL^T at the zone centre (present
        way), one reduced Bloch vector (sweep)."""
        centre = int(np.flatnonzero(~self.path.any(axis=1))[0])
        return self.path[[0, 1, centre]]


# ---- the two ways ----
@contextlib.contextmanager
def study_scope():
    """What model.study.run_study keeps between the builds of one study: orderings and analyses of the direct
    solvers."""
    from open_sol.solvers.cudss_factor import cudss_orderings_kept
    from open_sol.solvers.host_direct import host_analyses_kept
    with cudss_orderings_kept(), host_analyses_kept():
        yield


@dataclass(frozen=True, eq=False)
class FullPass:
    """A full solve at every Bloch vector: omegas [rad/s] per Bloch vector (at least N_BANDS unless a warning says so),
    seconds (nk,), the share of them outside the eigen solves (assembly), {warning: Bloch vector indices}."""
    omegas: list
    seconds: np.ndarray
    assembly_seconds: float
    warnings: dict


@dataclass(frozen=True, eq=False)
class SweepPass:
    """The arrays of a BlochBandSweep, without the basis that it keeps alive."""
    omega: np.ndarray
    residuals: np.ndarray
    exact: np.ndarray
    converged: np.ndarray
    warnings: list
    basis_size: int
    full_seconds: float


def full_pass(crystal, path) -> FullPass:
    """The present way (module docstring)."""
    from open_sol.solvers.cudss_factor import reset_external_high_water
    backend = crystal.options.backend
    omegas, seconds, eigen_seconds, warnings = [], [], 0.0, {}
    with study_scope():
        for index, wave_vector in enumerate(path):
            reset_external_high_water()   # as at the start of every build: the plan of the one before is freed
            started = runners._clock(backend)
            solver = crystal.solver(wave_vector)
            solve = solver.solve_eigenfrequencies(N_BANDS + EXTRA_MODES)
            seconds.append(runners._clock(backend) - started)
            del solver
            gc.collect()   # its device arrays go before the next one is built, as with a closed session; not timed
            eigen_seconds += solve.info['seconds']
            found = [resonance.omega for resonance in solve.resonances]
            if crystal.dimensions == 2 and not np.any(wave_vector):
                found.append(0.0)   # the uniform field, which the eigen solve drops as static: a band of the sweep
            omegas.append(np.array(found, dtype=np.complex128))
            for text in solve.info['warnings']:
                warnings.setdefault(text, []).append(index)
    seconds = np.array(seconds)
    return FullPass(omegas, seconds, float(seconds.sum()) - eigen_seconds, warnings)


def sweep_pass(crystal, path, tolerance=None, extra_modes=EXTRA_MODES) -> SweepPass:
    """The new way: one solver, bloch_band_sweep over the path."""
    from open_sol.physics.em.bloch_bands import bloch_band_sweep
    with study_scope():
        sweep = bloch_band_sweep(crystal.solver(path[0]), path, N_BANDS, tolerance=tolerance, extra_modes=extra_modes)
    if sweep.hermitian == crystal.lossy:
        raise RuntimeError(f'{crystal.label}: the pencil was taken as {"" if sweep.hermitian else "non-"}Hermitian')
    return SweepPass(sweep.omega, sweep.residuals, sweep.exact, sweep.converged, sweep.warnings,
                     sweep.basis_size, sweep.exact_seconds)


def timed_pass(function, warm_up, options):
    """(result, seconds) of the fastest warm pass of function(). warm_up() takes the place of its first call, since a
    whole pass is long; None: an earlier table ran the same code already."""
    results, first = [], [warm_up]

    def call():
        if first:
            prepare = first.pop()
            if prepare is not None:
                prepare()
        else:
            results.append(function())
    timing = timed_repeats(call, options.repeat, options.backend)
    return results[int(np.argmin(timing.all_seconds))], timing.seconds


# ---- comparison ----
def matched_errors(crystal, sweep, reference):
    """(errors (nk, N_BANDS) of the sweep's bands, nan without a partner, missed bands (nk,)). Pairs by value, each band
    once, with the smallest sum of differences. missed: wanted bands (the N_BANDS of the reference nearest the target in
    omega^2) without a partner, but for those at the edge of the wanted set when all bands of the sweep have a partner:
    of two bands equally far from the target either one is right."""
    from scipy.optimize import linear_sum_assignment
    errors, missed = np.full(sweep.omega.shape, np.nan), np.zeros(len(reference), dtype=np.int64)
    for index, (found, known) in enumerate(zip(sweep.omega / crystal.omega, reference)):
        known = known / crystal.omega
        moduli = np.abs(known)
        with np.errstate(divide='ignore', invalid='ignore'):
            differences = np.where(moduli > 0.0, np.abs(found[:, None] - known) / moduli,
                                   0.5 * np.abs(found[:, None]) ** 2)   # omega = 0: d omega / omega = d(omega^2) / 2
        # capped, so that a band without a partner cannot pull others from theirs; nan: not found
        cost = np.minimum(np.nan_to_num(differences, nan=MATCH_TOLERANCE), MATCH_TOLERANCE)
        rows, columns = linear_sum_assignment(cost)
        paired = cost[rows, columns] < MATCH_TOLERANCE
        rows, columns = rows[paired], columns[paired]
        errors[index, rows] = cost[rows, columns]
        distances = np.abs(known ** 2 - 1.0)
        lost = np.setdiff1d(np.argsort(distances, kind='stable')[:N_BANDS], columns)
        if rows.size == N_BANDS:
            lost = lost[distances[lost] < np.max(np.abs(found ** 2 - 1.0)) - EDGE_MARGIN]
        missed[index] = lost.size
    return errors, missed


def finite_part(values):
    values = np.asarray(values)
    return values[np.isfinite(values)]


def largest(values):
    """Largest finite value, None without one."""
    values = finite_part(values)
    return float(values.max()) if values.size else None


def median(values):
    values = finite_part(values)
    return float(np.median(values)) if values.size else None


def accuracy(sweep, errors, missed):
    """The columns that all tables share; the errors are those of the reduced Bloch vectors."""
    reduced = ~sweep.exact
    return {'full_solves': int(np.count_nonzero(sweep.exact)), 'basis_size': sweep.basis_size,
            'error_max': largest(errors[reduced]), 'error_median': median(errors[reduced]),
            'missed': int(missed.sum()), 'unconverged': int(np.count_nonzero(~sweep.converged)),
            'warnings': len(sweep.warnings)}


def observed_order(residuals, errors, noise):
    """p of error ~ residual^p over many bands: the slope through the medians of each decade of the residual (one band
    alone scatters with its distance to the bands outside the basis); None with fewer than two decades above the noise
    of the reference."""
    usable = np.isfinite(errors) & np.isfinite(residuals) & (residuals > 0.0)
    x, y = np.log10(residuals[usable]), np.log10(np.maximum(errors[usable], 1e-17))   # an error can be exactly 0
    decades = np.floor(x)
    points = []
    for decade in np.unique(decades):
        inside = decades == decade
        if np.count_nonzero(inside) >= MIN_DECADE_BANDS:
            points.append((np.median(x[inside]), np.median(y[inside])))
    points = [point for point in points if point[1] > math.log10(FLOOR_MARGIN * max(noise, 1e-16))]
    if len(points) < 2:
        return None
    return float(np.polyfit(*np.transpose(points), 1)[0])


# ---- tables ----
def sweep_table(crystals, options):
    """Report of every crystal at the default tolerance; returns {crystal: (FullPass, noise of the reference)}."""
    report = Report('bloch_bands_sweep', SWEEP_COLUMNS, options)
    references = {}
    for crystal in crystals:
        path, warm_up_path = crystal.path, crystal.warm_up_path()
        print(f'{crystal.label}: full solves at {len(path)} Bloch vectors, then the sweep', flush=True)
        full, _ = timed_pass(lambda: full_pass(crystal, path), lambda: full_pass(crystal, warm_up_path), options)
        full_seconds = float(full.seconds.sum())   # without the garbage collections between the solvers
        sweep, seconds = timed_pass(lambda: sweep_pass(crystal, path), lambda: sweep_pass(crystal, warm_up_path),
                                    options)
        errors, missed = matched_errors(crystal, sweep, full.omegas)
        noise = largest(errors[sweep.exact])
        references[crystal] = full, noise or 0.0
        report.add({'problem': crystal.label, 'unknowns': crystal.unknowns, 'bloch_vectors': len(path),
                    'every_k': full_seconds, 'every_k_assembly': full.assembly_seconds, 'sweep': seconds,
                    'sweep_full': sweep.full_seconds, 'sweep_reduced': seconds - sweep.full_seconds,
                    'speed_up': full_seconds / seconds, 'error_full': noise, **accuracy(sweep, errors, missed)})
        for text in sweep.warnings:
            report.note(f'{crystal.label}, sweep: {text}')
        for text, indices in full.warnings.items():
            report.note(f'{crystal.label}, full solve at {len(indices)} Bloch vectors: {text}')
    report.note(f'{N_BANDS} bands nearest omega a / (2 pi c0) = {TARGETS[2]:g} (2D) and {TARGETS[3]:g} (3D), relative '
                'residual asked of the sweep: its default (1e-4 lossless, 1e-6 lossy). Eigen solver factorization '
                f'{options.factorization}.')
    report.note(f'every_k: a full solve at every Bloch vector, {N_BANDS + EXTRA_MODES} resonances each, as in the full '
                'solves of the sweep, so that the bands nearest the target are surely among them; for '
                f'{N_BANDS} alone a user would wait somewhat less. every_k_assembly: its part outside the eigen '
                'solves.')
    report.note('sweep = sweep_full (its full solves) + sweep_reduced (assembly, basis, projections, residuals; host '
                'numpy on both backends).')
    report.note('error_max, error_median: the reduced Bloch vectors; error_full: the others, the noise of the '
                'reference. At omega = 0 (2D zone centre) half of |omega / omega_target|^2 stands for the relative '
                'difference.')
    report.note('missed: wanted bands of the full solves that the sweep lacks. A band that only the sweep found also '
                'counts here: check such a Bloch vector by a full solve with more resonances.')
    report.note('At the zone centre the present way can use a symmetric factor (LDL^T), the sweep takes the LU at '
                'every k. Left out of every_k: validation, geometry and material painting of the build per sweep '
                'value, and the stored results.')
    report.finish()
    return references


def tolerance_table(crystals, references, tolerances, options):
    """Report of the error against the residual asked for."""
    report = Report('bloch_bands_tolerance', TOLERANCE_COLUMNS, options)
    orders = []
    for crystal in crystals:
        full, noise = references[crystal]
        residuals, errors = [], []   # of the reduced Bloch vectors, all tolerances
        for tolerance in tolerances:
            sweep, seconds = timed_pass(lambda: sweep_pass(crystal, crystal.path, tolerance), None, options)
            row_errors, missed = matched_errors(crystal, sweep, full.omegas)
            reduced = ~sweep.exact
            residuals.append(sweep.residuals[reduced].ravel())
            errors.append(row_errors[reduced].ravel())
            report.add({'problem': crystal.label, 'tolerance': tolerance, 'sweep': seconds,
                        'speed_up': float(full.seconds.sum()) / seconds, 'residual_max': largest(residuals[-1]),
                        **accuracy(sweep, row_errors, missed)})
        order = observed_order(np.concatenate(residuals), np.concatenate(errors), noise)
        orders.append(f"{crystal.label}: {'not resolved' if order is None else format(order, '.2f')} (expected "
                      f"{1 if crystal.lossy else 2}; noise of the reference {noise:.1e})")
    report.note('Observed p of error ~ residual^p, over all bands and tolerances (medians per decade of the residual): '
                + '; '.join(orders) + '.')
    report.note('Expected: 2 without loss, 1 with loss as the limit of small residuals. A weak loss is nearly '
                'Hermitian, so its larger residuals can still show an order between the two.')
    report.note('residual_max: of the reduced Bloch vectors. The residual of a band is that of omega^2, half of its '
                'error is that of omega.')
    report.finish()


def scan_table(crystals, references, extra_mode_counts, strides, options):
    """Report of extra_modes on the whole path and of thinner paths, at the default tolerance."""
    report = Report('bloch_bands_modes_and_points', SCAN_COLUMNS, options)
    for crystal in crystals:
        full, _ = references[crystal]
        for extra_modes, stride in (*((count, 1) for count in extra_mode_counts),
                                    *((EXTRA_MODES, stride) for stride in strides)):
            path = crystal.path[::stride]
            sweep, seconds = timed_pass(lambda: sweep_pass(crystal, path, extra_modes=extra_modes), None, options)
            errors, missed = matched_errors(crystal, sweep, full.omegas[::stride])
            full_seconds = float(full.seconds[::stride].sum())
            report.add({'problem': crystal.label, 'extra_modes': extra_modes, 'bloch_vectors': len(path),
                        'every_k': full_seconds, 'sweep': seconds, 'speed_up': full_seconds / seconds,
                        **accuracy(sweep, errors, missed)})
    report.note('First the extra modes per full solve on the whole path, then thinner paths between the same corners '
                f'with {EXTRA_MODES} extra modes. every_k: the seconds of the same Bloch vectors in the first table '
                f'({N_BANDS + EXTRA_MODES} resonances each).')
    report.note('Few extra modes make a full solve cheaper and the basis poorer, and a band that no neighbouring full '
                'solve knows is missed without a sign: look at missed.')
    report.finish()


def parsed_options(argv):
    parser = argument_parser(__doc__)
    parser.set_defaults(repeat=1)
    parser.add_argument('--factorization', choices=FACTORIZATIONS, default=None,
                        help='of the eigen solver, for both ways (default: cudss_mixed on the gpu, superlu on the cpu)')
    parser.add_argument('--cells-2d', type=int, nargs='+', default=None, help='cells per axis of the 2D grids')
    parser.add_argument('--cells-3d', type=int, default=None, help='cells per axis of the 3D grid')
    options = parser.parse_args(argv)
    cells_2d, cells_3d = SIZES[options.backend, options.quick]
    options.cells_2d = tuple(sorted(set(options.cells_2d or cells_2d)))
    options.cells_3d = cells_3d if options.cells_3d is None else options.cells_3d
    if min(*options.cells_2d, options.cells_3d) < 8:
        parser.error('--cells-2d and --cells-3d must be at least 8')
    if options.factorization is None:
        options.factorization = 'cudss_mixed' if options.backend == 'gpu' else 'superlu'
    if options.factorization != 'superlu':
        from open_sol.solvers.cudss_factor import cudss_available
        if options.backend != 'gpu':
            parser.error(f'--factorization {options.factorization} needs --backend gpu')
        if not cudss_available():
            parser.error(f'--factorization {options.factorization} needs nvmath-python with cuDSS, which is not '
                         'installed; --factorization superlu factors on the host')
    return options


def main(argv=None):
    options = parsed_options(argv)
    steps = QUICK_PATH_STEPS if options.quick else PATH_STEPS
    smallest = options.cells_2d[0]
    rods = [Crystal(kind, cells, False, steps, options) for cells in options.cells_2d for kind in ('ez', 'hz')]
    lossy_rods = Crystal('ez', smallest, True, steps, options)
    ellipsoids, lossy_ellipsoids = (Crystal('3d', options.cells_3d, lossy, steps, options) for lossy in (False, True))
    references = sweep_table([*rods, lossy_rods, ellipsoids, lossy_ellipsoids], options)
    tolerance_table([rods[0], lossy_rods, ellipsoids, lossy_ellipsoids], references,
                    QUICK_TOLERANCES if options.quick else TOLERANCES, options)
    scan_table([rods[0], ellipsoids], references, QUICK_EXTRA_MODE_COUNTS if options.quick else EXTRA_MODE_COUNTS,
               QUICK_STRIDES if options.quick else STRIDES, options)


if __name__ == '__main__':
    main()
