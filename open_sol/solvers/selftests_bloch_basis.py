"""Self-test of solvers.bloch_basis: bands from a few full solves against dense eigenvalues at every Bloch vector, on a
1D chain (lossless and lossy) and on a 2D curl-curl operator with its static gradients. No model run, CPU."""
import numpy as np

from ..model.schema import SelfTestCase
from ..model.selftest_helpers import SubChecks

_CHAIN_CELLS = 60
_CHAIN_POINTS = 15
_CHAIN_CONTRAST = 0.1           # of the permittivity: gaps of ~5 % in frequency, near crossings between the samples
_CHAIN_LOSS = 0.02              # peak -Im of the permittivity, well below the contrast: no exceptional point near
_CHAIN_TOLERANCE = 1e-6
_CHAIN_MAX_SOLVES = 7           # < half of the points; the bands hold ~10 plane waves above 1e-6, 5 modes per solve
_CURL_CELLS = 10                # per direction: 200 unknowns, 100 of them static gradients
_CURL_POINTS = 21
_CURL_TOLERANCE = 1e-4
_CURL_MAX_SOLVES = 14
_ROUNDING = 1e-14               # x the largest |lambda| of the operator: rounding of the dense reference


class _DenseStructure:
    """A periodic structure as dense L(k) (nk, n, n), diagonal mass and unknown positions (n, d), solved completely at
    every k: the reference, and the 'full solver' of the sweep (its calls counted)."""

    def __init__(self, k_values, operators, mass, positions, target, n_modes, hermitian):
        self.k_values, self.operators, self.mass, self.positions = k_values, operators, mass, positions
        self.target, self.n_modes, self.hermitian = target, n_modes, hermitian
        self.solves = []
        self.values, self.modes = [], []
        root = np.sqrt(mass)
        for operator in operators:
            if hermitian:
                values, modes = np.linalg.eigh(operator / root[:, None] / root[None, :])
                modes = modes / root[:, None]
            else:
                values, modes = np.linalg.eig(operator / mass[:, None])
            self.values.append(values)
            self.modes.append(modes)
        self.rounding = _ROUNDING * max(np.max(np.abs(values)) for values in self.values)

    def apply_operator(self, index, vectors):
        return self.operators[index] @ vectors

    def phase(self, index, reference):
        step = np.atleast_1d(self.k_values[index] - self.k_values[reference])
        return np.exp(-1j * (self.positions @ step))

    def exact_modes(self, index):
        self.solves.append(index)
        nearest = np.argsort(np.abs(self.values[index] - self.target))[:self.n_modes]
        return self.values[index][nearest], self.modes[index][:, nearest]

    def reference(self, index, n_bands):
        """The n_bands exact eigenvalues nearest the target, ascending by their real part."""
        values = self.values[index]
        nearest = values[np.argsort(np.abs(values - self.target))[:n_bands]]
        return nearest[np.argsort(nearest.real)]

    def solve(self, n_bands, tolerance, **options):
        from .bloch_basis import solve_bands
        return solve_bands(self.k_values, self.apply_operator, self.mass, self.exact_modes, self.phase, n_bands,
                           self.target, tolerance=tolerance, hermitian=self.hermitian, **options)


def _difference(cells, wave_number):
    """Forward difference of unit period with the Bloch phase exp(-j k) per period, dense (cells, cells)."""
    matrix = np.zeros((cells, cells), dtype=np.complex128)
    rows = np.arange(cells)
    matrix[rows, rows] = -cells
    matrix[rows[:-1], rows[1:]] = cells
    matrix[-1, 0] = cells * np.exp(-1j * wave_number)
    return matrix


def _chain(target, n_modes, loss=0.0):
    """-u'' = lambda eps(x) u on a period of 1, eps = 1 + contrast cos(2 pi x) - j loss (1 + sin(2 pi x)) / 2, k from 0
    through the zone edge pi (not a sample) to 1.5 pi."""
    k_values = np.linspace(0.0, 1.5 * np.pi, _CHAIN_POINTS)
    x = np.arange(_CHAIN_CELLS) / _CHAIN_CELLS
    mass = 1.0 + _CHAIN_CONTRAST * np.cos(2.0 * np.pi * x)
    if loss:
        mass = mass - 0.5j * loss * (1.0 + np.sin(2.0 * np.pi * x))
    operators = []
    for wave_number in k_values:
        difference = _difference(_CHAIN_CELLS, wave_number)
        operators.append(np.conj(difference).T @ difference)
    return _DenseStructure(k_values, operators, mass, x[:, None], target, n_modes, hermitian=not loss)


def _curl_curl(n_modes):
    """curl curl E = lambda eps E of (Ex, Ey) on a Yee grid of the unit square, k = (0.2 pi .. 0.9 pi, 0.4 pi), target
    4 pi^2: interior bands above the static gradients (lambda = 0, half of all modes)."""
    cells = _CURL_CELLS
    k_values = np.stack([np.linspace(0.2, 0.9, _CURL_POINTS) * np.pi, np.full(_CURL_POINTS, 0.4 * np.pi)], axis=1)
    index_x, index_y = (index.ravel() for index in np.indices((cells, cells)))   # order i * cells + j
    positions = np.concatenate([np.stack([index_x + 0.5, index_y], axis=1),
                                np.stack([index_x, index_y + 0.5], axis=1)]) / cells
    x, y = positions.T
    mass = 1.0 + 0.2 * np.cos(2.0 * np.pi * x) + 0.15 * np.cos(2.0 * np.pi * y)
    identity = np.eye(cells)
    operators = []
    for k_x, k_y in k_values:
        # H_z at (i + 1/2, j + 1/2): dEy/dx - dEx/dy
        curl = np.concatenate([-np.kron(identity, _difference(cells, k_y)),
                               np.kron(_difference(cells, k_x), identity)], axis=1)
        operators.append(np.conj(curl).T @ curl)
    return _DenseStructure(k_values, operators, mass, positions, 4.0 * np.pi ** 2, n_modes, hermitian=True)


def _sweep_checks(checks, name, structure, n_bands, tolerance, max_solves, value_tolerance):
    """The bands of one structure against its dense eigenvalues; returns the details."""
    bands = structure.solve(n_bands, tolerance)
    n_points = len(structure.k_values)
    checks.add(f'{name}_converged', bool(bands.converged.all()) and not bands.warnings, bands.warnings)
    checks.add_bound(f'{name}_full_solves', bands.n_exact, max_solves)
    checks.add(f'{name}_solves_counted', sorted(structure.solves) == np.flatnonzero(bands.exact).tolist(),
               sorted(int(index) for index in structure.solves))
    checks.add_bound(f'{name}_residuals', np.max(bands.residuals), tolerance)
    reference = np.array([structure.reference(index, n_bands) for index in range(n_points)])
    scale = np.maximum(np.abs(reference), 1e-3 * np.max(np.abs(reference)))   # lambda = 0 of the chain at k = 0
    errors = np.abs(bands.eigenvalues - reference) / scale
    checks.add_error(f'{name}_eigenvalues', np.max(errors), value_tolerance)
    if structure.hermitian:   # Krylov-Weinstein: an exact eigenvalue within the radius
        distances = np.array([[np.min(np.abs(structure.values[index] - value)) for value in bands.eigenvalues[index]]
                              for index in range(n_points)])
        checks.add_bound(f'{name}_within_radius', np.max(distances - bands.radii), structure.rounding)
    root = np.sqrt(np.abs(structure.mass))[:, None]
    excess = 0.0   # radius recomputed from the returned vectors, beyond the reported one
    for index in range(n_points):
        vectors = bands.vectors(index)
        remainder = (structure.operators[index] @ vectors
                     - structure.mass[:, None] * vectors * bands.eigenvalues[index])
        radii = np.linalg.norm(remainder / root, axis=0) / np.linalg.norm(vectors * root, axis=0)
        excess = max(excess, float(np.max(radii - 1.01 * bands.radii[index])))
    checks.add_bound(f'{name}_vectors', excess, structure.rounding)
    return {'full_solves': bands.n_exact, 'points': n_points, 'basis_size': bands.basis_size,
            'skipped_pairs': int(bands.skipped.sum()), 'worst_residual': float(np.max(bands.residuals)),
            'worst_error': float(np.max(errors))}


def _check_bloch_basis(results_by_name):
    """Lowest and interior bands of the chain, the lossy chain, the curl-curl operator; the limit of full solves, a
    cancel and the refusals."""
    checks, details = SubChecks(), {}
    interior = (2.5 * np.pi) ** 2   # the second and the third band leave and enter the wanted pair along the path
    chain = (_CHAIN_TOLERANCE, _CHAIN_MAX_SOLVES)
    details['lowest'] = _sweep_checks(checks, 'lowest', _chain(0.0, 5), 3, *chain, 1e-8)
    details['interior'] = _sweep_checks(checks, 'interior', _chain(interior, 5), 2, *chain, 1e-8)
    details['lossy'] = _sweep_checks(checks, 'lossy', _chain(interior, 5, loss=_CHAIN_LOSS), 2, *chain, 1e-5)
    details['curl_curl'] = _sweep_checks(checks, 'curl_curl', _curl_curl(5), 2, _CURL_TOLERANCE, _CURL_MAX_SOLVES,
                                         1e-5)

    limited = _chain(0.0, 3)   # 2 x 3 modes cannot hold three bands to 1e-9
    bands = limited.solve(3, 1e-9, max_exact=2)
    checks.add('limit_reported', bands.n_exact == 2 and not bands.converged.all() and len(bands.warnings) > 0,
               bands.warnings)

    def cancel():
        raise RuntimeError('cancelled')

    checks.add_raises('checkpoint_cancels', lambda: limited.solve(3, 1e-6, checkpoint=cancel), RuntimeError)
    checks.add_raises('refuses_too_few_modes', lambda: limited.solve(4, 1e-6))
    limited.mass = limited.mass * (1.0 - 0.1j)
    checks.add_raises('refuses_complex_hermitian_mass', lambda: limited.solve(3, 1e-6))
    return checks.result(**details)


BLOCH_BASIS_SELFTEST_CASES = (
    SelfTestCase(
        name='solver_bloch_basis',
        label='Band structure from a few full solves agrees with a full solve at every Bloch vector',
        description='solvers.bloch_basis.solve_bands against the dense eigenvalues at every Bloch vector k. 1D chain '
                    f'(-u\'\' = lambda eps u, {_CHAIN_CELLS} cells, eps = 1 + {_CHAIN_CONTRAST:g} cos(2 pi x)) at '
                    f'{_CHAIN_POINTS} k from 0 across the zone edge (near crossings): the 3 lowest bands (lambda = 0 '
                    'at k = 0 included) and the 2 bands nearest an interior target, whose set changes along k, '
                    f'relative error <= 1e-8 (second order in the residual {_CHAIN_TOLERANCE:g}, plus rounding); with '
                    f'loss (Im eps up to -{_CHAIN_LOSS:g}, general eigenproblem) <= 1e-5 (first order in the '
                    f'residual). 2D curl-curl operator on {_CURL_CELLS} x {_CURL_CELLS} Yee cells, half of whose '
                    f'modes are static gradients, 2 interior bands at {_CURL_POINTS} k, residual {_CURL_TOLERANCE:g}, '
                    'error <= 1e-5. '
                    f'At most {_CHAIN_MAX_SOLVES} and {_CURL_MAX_SOLVES} full solves; every band within its radius of '
                    'an exact eigenvalue; residuals of the returned modes recomputed; the limit of full solves warns; '
                    'the checkpoint cancels; too few modes and a complex mass under hermitian are refused.',
        specs=lambda: {}, check=_check_bloch_basis, max_wall_time=120.0, backends=('cpu',)),
)
