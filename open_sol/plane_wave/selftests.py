"""Self-test checks of the plane-wave band solver (CPU, no model run): plane waves of a homogeneous fcc cell, a layered
crystal against its closed-form dispersion (normal and oblique, interfaces on cell faces and inside cells), the
operator, the vectors and the zone centre against an explicitly built matrix, and the gap design against true bands and
the quarter-wave stack. The SelfTestCases that run them live in
model.selftests_plane_wave, which passes its SubChecks.add."""
import math
import warnings

import numpy as np

from ..core.constants import C0
from ..model.selftest_helpers import raises

# Tolerances (relative) and why:
_TIGHT = 1e-8           # residual tolerance of the solves compared with exact numbers of the same matrix
_EXACT = 1e-7           # their frequencies: the residual bounds the error of omega by 5e-9, round-off is far below
_DEFAULT = 1.2e-4       # frequencies at the default tolerance 2e-4: at most half of it, and float32 round-off
_MATRIX = 1e-12         # operator against the explicit matrix, complex128 (norms)
_MATRIX_SINGLE = 1e-5   # complex64: ~1e-7 per operation
_FIELDS = 1e-6          # <F_i | 1/eps | F_j>: off-diagonal parts are of first order in the residual
_LAYERS = 2e-3          # layers, 64 cells per period: second-order error, (h k)^2 / 24 x contrast ~ 7e-4 at most
_OBLIQUE = 4e-3         # interfaces in mid-cell: first moment of eps in the cut cell, h^2 / 8 instead of h^2 / 24
_ORDER = 2.5            # error of 32 / 64 cells: 4 at second order, 2 at first order (a wrong average of the cut cells)
# gap design: a step of 1e-5 (rms density) moves bands by ~1e-5 of their frequency; what first-order theory drops is
# smaller by that over the distance to the dropped bands (>= 1e-2 of the frequency), so ~1e-3 at most. The derivatives
# are complex64 (1e-7) and the dense complex128 bands have a round-off of 1e-13 / 1e-5
_DESIGN_STEP, _FIRST_ORDER = 1e-5, 5e-3
_DEGENERATE = 1e-9      # distance of a symmetry pair, omega L / c0 of order 6: round-off
# 24 cells: (h k)^2 / 24 ~ 1.6e-3 of each frequency in the dense layers, less in their difference; the rest is room for
# cells at the interfaces that stay a little grey
_QUARTER_WAVE = 1.5e-2

_A = 1e-6               # lattice constant [m]


# ---- helpers ----
def _within(add, name, error, tolerance, **details):
    error = float(error)
    add(name, math.isfinite(error) and error <= tolerance, error=error, tolerance=tolerance, **details)


def _relative(values, exact, floor=0.0):
    """Largest |values - exact| / max(exact, floor), entry by entry (positive numbers)."""
    return float(np.max(np.abs(values - exact) / np.maximum(exact, floor)))


def _layer_frequencies(n_wanted, eps, width, bloch, k_parallel):
    """The lowest omega a / c0 of a two-layer crystal of period 1 (eps[0] of thickness width, eps[1] the rest), Bloch
    phase `bloch` [rad] per period and wave number k_parallel along the layers: the roots of
        cos(bloch) = cos p1 cos p2 - (r + 1 / r) / 2 sin p1 sin p2,   p_i = q_i d_i,   q_i^2 = eps_i w^2 - k_parallel^2
    with r = q1 / q2 (E along the layers) and r = q1 eps2 / (q2 eps1) (H along the layers)."""
    from scipy.optimize import brentq
    roots = []
    for weights in ((1.0, 1.0), eps):
        def mismatch(w):
            q1, q2 = (np.sqrt(np.asarray(value * w * w - k_parallel ** 2, dtype=np.complex128)) for value in eps)
            ratio = (q1 / weights[0]) / (q2 / weights[1])
            p1, p2 = q1 * width, q2 * (1.0 - width)
            return ((np.cos(p1) * np.cos(p2) - 0.5 * (ratio + 1.0 / ratio) * np.sin(p1) * np.sin(p2)).real
                    - math.cos(bloch))
        w = np.linspace(1e-3, 14.0, 7001)
        values = mismatch(w)
        for i in np.flatnonzero(np.sign(values[:-1]) != np.sign(values[1:])):
            roots.append(brentq(lambda x: float(mismatch(x)), w[i], w[i + 1], xtol=1e-13, rtol=1e-13))
    return np.sort(roots)[:n_wanted]


def _explicit_matrix(crystal, k, basis, free):
    """<curl H_i | 1/eps | curl H_j> [1/m^2] of the plane waves (free G; e1, then e2) at the cells, by plain sums over
    cells and waves: no FFT and no formula of the operator module, only its basis vectors."""
    orders = np.stack(np.meshgrid(*[np.rint(np.fft.fftfreq(size) * size) for size in crystal.shape], indexing='ij'),
                      axis=-1).reshape(-1, 3)[free] + k
    q = orders @ crystal.reciprocal
    cells = np.stack(np.meshgrid(*[np.arange(size) / size for size in crystal.shape], indexing='ij'),
                     axis=-1).reshape(-1, 3)
    phase = np.exp(-2j * math.pi * orders @ cells.T)
    curls = np.concatenate([-1j * np.cross(q, direction[:, free].T)[:, :, None] * phase[:, None, :]
                            for direction in basis])
    tensor = np.empty((3, 3, crystal.n_cells))
    for part, (i, j) in zip(crystal._tensor, ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))):
        tensor[i, j] = tensor[j, i] = part
    return np.einsum('iac,abc,jbc->ij', curls.conj(), tensor, curls, optimize=True) / crystal.n_cells


def _random_crystal():
    """A skew cell of 5 x 4 x 3 cells (the even axis has a Nyquist plane) with a random positive definite tensor."""
    from .crystal import PhotonicCrystal
    rng = np.random.default_rng(5)
    lattice = _A * np.array([[1.0, 0.1, 0.0], [0.3, 0.9, 0.2], [-0.1, 0.25, 0.8]])
    root = rng.uniform(-0.25, 0.25, (5, 4, 3, 3, 3)) + 0.5 * np.eye(3)
    full = np.einsum('...ab,...cb->...ac', root, root) + 0.05 * np.eye(3)
    return PhotonicCrystal(lattice, np.stack([full[..., i, j] for i, j in
                                              ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))], axis=-1))


# ---- cases ----
def check_plane_wave_homogeneous(add):
    """Empty lattice of an fcc cell: omega = c0 |k + G| / sqrt(eps), every level twice; refusals."""
    from .crystal import PhotonicCrystal, averaged_inverse_eps
    lattice = 0.5 * _A * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    eps, shape = 2.25, (6, 5, 5)
    crystal = PhotonicCrystal(lattice, averaged_inverse_eps(lattice, shape, lambda x, y, z: eps, supersample=1))
    k = np.array([[0.13, 0.21, -0.08], [0.17, 0.24, -0.05]])
    orders = np.stack(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing='ij'), axis=-1).reshape(-1, 3)
    # conventional reciprocal vectors of fcc: (2 pi / a) (-1, 1, 1), (1, -1, 1), (1, 1, -1)
    reciprocal = 2.0 * math.pi / _A * np.array([[-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0]])
    levels = np.sort(np.linalg.norm((k[:, None, :] + orders) @ reciprocal, axis=2), axis=1)[:, :6]
    exact = C0 / math.sqrt(eps) * np.repeat(levels, 2, axis=1)
    result = crystal.bands(k, 12, backend='cpu', tolerance=_TIGHT)
    _within(add, 'empty_lattice', _relative(result.omega, exact), _EXACT)
    add('empty_lattice_converged', bool(result.converged.all()) and not result.warnings)
    _within(add, 'normalised_frequency', _relative(result.normalised(_A), result.frequency * _A / C0), 1e-12)
    single = np.full((3, 3, 3), 0.25)
    lossy, metal = single.astype(np.complex128), single.copy()
    lossy[0, 0, 0] += 1e-3j
    metal[1, 1, 1] = -0.1
    indefinite = np.zeros((3, 3, 3, 6))
    indefinite[..., :3], indefinite[..., 3] = 1.0, 1.5
    for name, values in (('loss', lossy), ('metal', metal), ('indefinite', indefinite), ('nan', single * np.nan),
                         ('two_cells', single[:2])):
        add(f'refused_{name}', raises(lambda: PhotonicCrystal(lattice, values)))
    add('refused_nan_k', raises(lambda: crystal.bands([[np.nan, 0.0, 0.0]], 2, backend='cpu')))


def check_plane_wave_layers(add):
    """Two-layer crystal (ny = nz = 1): normal incidence with the interfaces on cell faces, oblique propagation (both
    polarisations) with the interfaces in mid-cell, both of second order in the cell size; the normal of a skew cell."""
    from .crystal import PhotonicCrystal, averaged_inverse_eps
    eps, width, lattice = (4.0, 1.0), 0.25, _A * np.eye(3)

    def error(n_cells, offset, k, n_bands):
        def layers(x, y, z):
            return np.where((x / _A - offset / n_cells) % 1.0 < width, eps[0], eps[1])
        crystal = PhotonicCrystal(lattice, averaged_inverse_eps(lattice, (n_cells, 1, 1), layers, (4, 1, 1)))
        result = crystal.bands([k], n_bands, backend='cpu', tolerance=_TIGHT)
        exact = _layer_frequencies(n_bands, eps, width, 2.0 * math.pi * k[0], 2.0 * math.pi * k[1])
        return _relative(result.normalised(_A)[0] * 2.0 * math.pi, exact)
    for name, offset, k, n_bands, tolerance in (('normal', 0.0, (0.3, 0.0, 0.0), 8, _LAYERS),
                                                ('oblique', 0.5, (0.3, 0.3, 0.0), 6, _OBLIQUE)):
        coarse, fine = error(32, offset, k, n_bands), error(64, offset, k, n_bands)
        _within(add, f'{name}_frequencies', fine, tolerance)
        add(f'{name}_second_order', bool(coarse >= _ORDER * fine), ratio=float(coarse / fine), at_least=_ORDER)
    # a face parallel to the lattice plane (a2, a3) through the middle of a cell of a skew grid: n = b1 / |b1|
    skew = _A * np.array([[1.0, 0.4, 0.0], [0.0, 3.0, 0.0], [0.2, 0.0, 0.5]])
    normal = np.cross(skew[1], skew[2])
    normal /= np.linalg.norm(normal)
    distance = float(skew[0] @ normal)
    tensor = averaged_inverse_eps(skew, (3, 1, 1), lambda x, y, z: np.where(
        x * normal[0] + y * normal[1] + z * normal[2] < 0.5 * distance, 4.0, 1.0), 4)[1, 0, 0]
    along, across = 0.5 * (1.0 / 4.0 + 1.0), 1.0 / 2.5
    expected = across * np.eye(3) + (along - across) * np.outer(normal, normal)
    _within(add, 'skew_normal', np.max(np.abs(tensor - expected[(0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)])), 1e-12)


def check_plane_wave_operator(add):
    """Random tensor crystal on a skew cell: operator, bands, curl fields, carried vectors and k = 0 against the
    explicit matrix."""
    crystal = _random_crystal()
    k = np.array([0.21, -0.13, 0.34])
    operator = crystal.operator(np, rows_per_launch=4)
    operator.set_k(k)
    e1, e2, length = operator.basis(k)
    q = operator._wave_vectors(k)
    products = [np.max(np.abs(np.cross(e1, e2, axis=0) * length - q)) / np.max(length),
                np.max(np.abs(np.sum(e1 * e1, axis=0) - 1.0)), np.max(np.abs(np.sum(e2 * e2, axis=0) - 1.0)),
                np.max(np.abs(np.sum(e1 * e2, axis=0)))]
    _within(add, 'basis', max(products), 1e-13)
    free = np.flatnonzero(operator.mask[:crystal.n_cells])
    add('nyquist_plane_masked', free.size == 5 * 3 * 3)
    unknowns = np.flatnonzero(operator.mask)
    explicit = _explicit_matrix(crystal, k, (e1, e2), free)
    size = np.linalg.norm(explicit)
    for dtype, tolerance in ((np.complex128, _MATRIX), (np.complex64, _MATRIX_SINGLE)):
        units = np.zeros((unknowns.size, 2 * crystal.n_cells), dtype=dtype)
        units[np.arange(unknowns.size), unknowns] = 1.0
        rows = np.empty_like(units)
        operator.stiffness(units, rows)
        matrix = (rows[:, unknowns].T - operator.shift * np.eye(unknowns.size)) / crystal._length ** 2
        _within(add, f'matrix_{np.dtype(dtype).name}', np.linalg.norm(matrix - explicit) / size, tolerance)
        _within(add, f'hermitian_{np.dtype(dtype).name}', np.linalg.norm(matrix - matrix.conj().T) / size, tolerance)

    def exact_bands(point, n_bands):
        operator.set_k(point)
        waves = np.flatnonzero(operator.mask[:crystal.n_cells])
        levels = np.linalg.eigvalsh(_explicit_matrix(crystal, point, operator.basis(point)[:2], waves))
        n_zero = 0 if operator.zero_index is None else 2
        return C0 * np.sqrt(np.concatenate((np.zeros(n_zero), levels[:n_bands - n_zero])))
    # through the zone centre: carried start vectors into and out of k = 0
    path, n_bands = np.array([k, [0.1, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.12, 0.0]]), 8
    exact = np.array([exact_bands(point, n_bands) for point in path])
    result = crystal.bands(path, n_bands, backend='cpu', tolerance=_TIGHT, keep_vectors=True)
    add('path_converged', bool(result.converged.all()), iterations=result.iterations.tolist())
    _within(add, 'path_bands', _relative(result.omega, exact, exact[0, 0]), _EXACT)
    add('two_zero_bands', bool(np.all(result.omega[2, :2] == 0.0) and result.omega[2, 2] > 0.0))
    loose = crystal.bands(path, n_bands, backend='cpu')
    _within(add, 'path_bands_default_tolerance', _relative(loose.omega, exact, exact[0, 0]), _DEFAULT)
    fields = crystal.curl_fields(k, result.vectors[0], 'cpu').reshape(n_bands, 3, -1)
    tensor = crystal._tensor[np.array([[0, 3, 4], [3, 1, 5], [4, 5, 2]])]
    projected = np.einsum('iac,abc,jbc->ij', fields.conj(), tensor, fields, optimize=True) / crystal.n_cells
    levels = (exact[0] / C0) ** 2
    _within(add, 'curl_fields', np.max(np.abs(projected - np.diag(levels))) / levels[-1], _FIELDS)
    add('curl_fields_of_zero_bands', not np.any(crystal.curl_fields(path[2], result.vectors[2][:2], 'cpu')))
    # vectors carried to another k keep the part of h_G perpendicular to the new wave vectors
    n = crystal.n_cells
    rows = result.vectors[0][:3]
    operator.set_k(path[1])
    new_1, new_2, _ = operator.basis(path[1])
    h = rows[:, None, :n] * e1 + rows[:, None, n:] * e2
    expected = np.concatenate((np.sum(h * new_1, axis=1), np.sum(h * new_2, axis=1)), axis=1)
    _within(add, 'carried_vectors', np.max(np.abs(operator.carried(rows, k) - expected)), 1e-6)
    gap = crystal.gap(result, 4)
    lower, upper = exact[:, 3].max(), exact[:, 4].min()
    _within(add, 'relative_gap', abs(gap['relative_gap'] - 2.0 * (upper - lower) / (upper + lower)), 1e-6)


def check_plane_wave_gap_design(add):
    """design_gap: the first-order model through ties, filter and projection against true bands at a degeneracy, the
    climb of a layered crystal to the quarter-wave stack, refusals."""
    _check_first_order_model(add)
    _check_quarter_wave_climb(add)


def _check_first_order_model(add):
    """Square lattice, 5 x 5 cells, density with the symmetry of the square (C4v about the centre of cell 0): at k = 0
    each polarisation has a pair of equal bands. A random change of 13 variables tied by the half turn alone lowers the
    symmetry to C2 and splits the pairs."""
    from .gap_design import _GapProblem, symmetry_map
    lattice, shape, beta = _A * np.eye(3), (5, 5, 1), 2.0
    quarter_turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    # the cells (+-a, +-b), (+-b, +-a) with 0 <= b <= a <= 2: six orbits
    add('orbits_of_the_square', int(symmetry_map(lattice, shape, [quarter_turn, np.diag([1.0, -1.0, 1.0])]).max()) == 5)
    half_turn = symmetry_map(lattice, shape, [np.diag([-1.0, -1.0, 1.0])])
    wave = np.cos(2.0 * math.pi * np.arange(5) / 5.0)
    density = (0.5 + 0.15 * (wave[:, None] + wave))[:, :, None]
    problem = _GapProblem(lattice, shape, 1.0, 4.0, [[0.0, 0.0, 0.0], [0.2, 0.1, 0.0]], 3, n_above=8,
                          cell_map=half_turn, filter_radius=0.35 * _A, backend='cpu', precision='double')
    add('tied_variables', problem.n_variables == 13)
    x = problem.variables(density)
    design = problem.evaluate(x, beta)
    # bands 3 to 10 at k = 0 come from the eight waves |G| = 2 pi / a
    distances = np.diff(design.levels[0, 2:10])
    pair = int(np.argmin(distances))
    _within(add, 'symmetry_pair', distances[pair], _DEGENERATE)
    model, (_, first, stop, moving) = problem.model(design)
    direction = np.random.default_rng(7).standard_normal(problem.n_variables)
    direction /= np.linalg.norm(direction)
    levels = design.levels[:, first:stop]
    _within(add, 'model_at_the_design', np.max(np.abs(model.levels(0.0 * direction) - levels)), 1e-12)
    for name, step in (('plus', _DESIGN_STEP * direction), ('minus', -_DESIGN_STEP * direction)):
        trial = problem.evaluate(problem.moved(x, step), beta).levels
        shift = float(np.max(np.abs(trial[:, first:stop] - levels)[moving]))
        error = float(np.max(np.abs(trial[:, first:stop] - model.levels(step))[moving])) / shift
        _within(add, f'first_order_levels_{name}', error, _FIRST_ORDER, shift=shift)
        split = float(np.diff(trial[0, 2:10])[pair]) / shift
        add(f'pair_split_{name}', split > 1e-3, split=split)


def _check_quarter_wave_climb(add):
    """Layers of eps 4 and 1: the largest first gap of all layered crystals is that of the quarter-wave stack,
    (4 / pi) asin((n1 - n2) / (n1 + n2)), with the thickness 1 / 3 of the denser layers (8 of 24 cells). Every band
    is double (two polarisations). The start is a weak cosine about a cell face, so that 8 cells fit symmetrically."""
    from .gap_design import design_gap
    lattice, n_cells = _A * np.eye(3), 24
    start = (0.5 + 0.1 * np.cos(2.0 * math.pi * (np.arange(n_cells) + 0.5) / n_cells)).reshape(-1, 1, 1)
    k = [[0.5, 0.0, 0.0], [0.35, 0.0, 0.0]]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)      # the gap of a few k_points is an upper bound
        design = design_gap(lattice, start, 1.0, 4.0, k, 2, n_above=4, radius=0.1, min_gain=1e-5, max_iterations=60,
                            backend='cpu')
    exact = 4.0 / math.pi * math.asin(1.0 / 3.0)
    gap = design.gap['relative_gap']
    _within(add, 'quarter_wave_gap', abs(gap - exact) / exact, _QUARTER_WAVE, gap=gap, expected=exact,
            start=design.history[0]['gap'], trials=len(design.history) - 1, stop_reasons=design.stop_reasons)
    _within(add, 'dense_share', abs(float(design.density.mean()) - 1.0 / 3.0), 1.0 / n_cells)
    gaps = [row['gap'] for row in design.history]
    add('gap_never_falls', all(later >= earlier for earlier, later in zip(gaps, gaps[1:])))
    add('upper_bound_said', any('upper bound' in text for text in design.warnings))

    def refused(density=start, eps=(1.0, 4.0), k_points=k, n_below=2, **options):
        return raises(lambda: design_gap(lattice, density, *eps, k_points, n_below, backend='cpu', **options))
    add('refused_density', refused(density=start + 0.5))
    add('refused_eps_order', refused(eps=(4.0, 1.0)))
    add('refused_gap_above_zero_band', refused(k_points=[[0.0, 0.0, 0.0]], n_below=1))
    add('refused_unused_variable', refused(cell_map=2 * (np.arange(n_cells) // 2).reshape(-1, 1, 1)))
    add('refused_filter_below_cell', refused(filter_radius=0.5 * _A / n_cells))
