"""Exact group velocity and group-velocity dispersion of the Bloch bands of solid_mechanics_3d (tetrahedra): the first
and second derivatives of each discrete band omega(k) along one periodic axis from the k-derivative of the Bloch
prolongation, the bordered host factor they share with kerr.py, and the runtime and 'table' result of the
band_dispersion feature."""
# Convention (bloch3d): each hi-side dof stands for its lo-side master times e^{-j k L} per crossed period, u(x + L) =
# u(x) e^{-j k L} with exp(+j omega t): a band with d omega / d k > 0 carries its energy towards +axis.
# Derivatives (no finite differences): the prolongation row of a vector unknown whose image crosses n periods along the
# axis carries e^{-j k L n}, so dP/dk = -j L N P (N = diag n), and with A = P^H K P, B = P^H M P (K, M: the cell's
# full operators, independent of k):
#   A' = j L P^H [N, K] P,   A'' = -L^2 P^H [N, [N, K]] P,   [N, K]_ij = (n_i - n_j) K_ij   (B likewise with M);
# [N, K] is real antisymmetric, so A' and A'' are Hermitian. For a simple eigenpair A x = lambda B x, x^H B x = 1,
# y = P x (the full mode):
#   lambda'  = x^H (A' - lambda B') x = Re(j L y^H ([N, K] - lambda [N, M]) y),
#   (A - lambda B) x' = -C x,  C = A' - lambda' B - lambda B', fixed by x^H B x' = 0 through the bordered system
#   [[A - lambda B, B x], [x^H B, 0]] (lambda'' does not depend on that choice: x^H C x = 0),
#   lambda'' = x^H (A'' - lambda B'' - 2 lambda' B') x + 2 Re(x^H C x').
# omega = sqrt(lambda): group velocity v_g = omega' = lambda' / (2 omega) [m/s], dispersion curvature omega'' =
# (lambda'' - 2 omega'^2) / (2 omega) [m^2/s], GVD beta2 = d^2 k / d omega^2 = -omega'' / omega'^3 [s^2/m] (NaN where
# v_g = 0: k L a multiple of pi gives real modes and lambda' = 0 exactly, the real antisymmetric form vanishing). These
# are the derivatives of the discrete band itself (same mesh, same holds): a centred difference of eigenfrequency
# solves at k +- dk converges to them. lambda is the Rayleigh quotient of the solved mode (second-order accurate); the
# relative eigen residual is checked (RESIDUAL_LIMIT: the mode does not belong to these operators; RESIDUAL_WARNING:
# the derivatives are as inexact as the mode).
# A degenerate pair has no derivative of each band alone (the bordered matrix turns singular; near it lambda'' ~ |x2^H C
# x|^2 / gap): a listed partner within degeneracy_tolerance (|lambda_j - lambda| / lambda), an exactly singular bordered
# factor, or a gap below it found by inverse iteration on the bordered factor (DEGENERACY_ITERATIONS steps of (A -
# lambda B)^-1 on the B-complement of x, seeded deterministically; 1 / the B-norm growth of the last step is an upper
# bound of the gap to the nearest other band, listed or not) gives a NaN row and a warning naming the pair.
# relative_gap reports the smaller of the listed gap and that bound.
# Cost: per mode one complex (real at real phases) host SuperLU of the bordered reduced pencil (n_r + 1 unknowns) and
# 1 + DEGENERACY_ITERATIONS solves on it; the reduced K, M and the four commutators are formed once per solve.
import math

import numpy as np

TABLE_COLUMNS = ('resonance_number', 'frequency', 'wavenumber', 'group_velocity', 'dispersion_curvature', 'gvd_beta2',
                 'relative_gap', 'band')   # band: counted from zero frequency (modal.MechanicalResonance.band)
TABLE_UNITS = ('1', 'Hz', 'rad/m', 'm/s', 'm^2/s', 's^2/m', '1', '1')
AXES = ('x', 'y', 'z')
DEFAULT_DEGENERACY_TOLERANCE = 1e-6
DEGENERACY_ITERATIONS = 6
RESIDUAL_WARNING = 1e-9   # relative eigen residual ||(A - lambda B) x|| / ||A x||: derivatives as inexact as the mode
RESIDUAL_LIMIT = 1e-5     # above: the mode does not belong to the operators read here (ValueError)
_CROSSING_TOLERANCE = 1e-6   # |offset / L - round| of a dof image (a mesh whose periodic sides are no translates)
_SEED = 20260613             # deterministic start of the gap inverse iteration


# ---- the bordered factor (shared with kerr.py) ----
class BorderedFactor:
    """Host SuperLU of the bordered Hermitian system [[A, W], [W^H, 0]] (A sparse (n, n), W dense (n, c)), symmetrically
    equilibrated (S = 1 / sqrt|a_ii|, the border columns scaled to a unit largest entry: K and mass-weighted modes
    differ by ~1e20 in SI units, which SuperLU's pivot test would mistake for a zero pivot). solve(rhs (n,) / (n, r))
    -> the first n unknowns of [[A, W], [W^H, 0]] [x; mu] = [rhs; 0], i.e. A x = rhs - W mu with W^H x = 0. A
    RuntimeError of an exactly singular factor passes through. ordering (n,): the elimination order of A (None: minimum
    degree), the border last."""

    def __init__(self, matrix, border, ordering=None):
        import scipy.sparse
        from ...solvers.sparse_direct import _host_superlu
        matrix = matrix.tocsr()
        border = np.asarray(border)
        border = border.reshape(matrix.shape[0], -1)
        self.n = int(matrix.shape[0])
        diagonal = np.abs(matrix.diagonal())
        scale = np.ones(self.n)
        nonzero = diagonal > 0.0
        scale[nonzero] = 1.0 / np.sqrt(diagonal[nonzero])
        self.scale = scale
        scaling = scipy.sparse.diags(scale)
        scaled = (scaling @ matrix @ scaling).tocsr()
        columns = scale[:, None] * border
        largest = np.abs(columns).max(axis=0) if columns.size else np.zeros(0)
        if np.any(~(largest > 0.0)):
            raise ValueError('bordered factor: a border column is zero (a constraint vector without free entries)')
        columns = columns / largest[None, :]
        self.n_border = int(columns.shape[1])
        if self.n_border:
            block = scipy.sparse.csr_matrix(columns)
            full = scipy.sparse.bmat([[scaled, block], [block.conj().T, None]], format='csc')
        else:
            full = scaled.tocsc()
        self.complex = bool(np.iscomplexobj(full.data))
        self._ordering = None if ordering is None else np.concatenate([ordering, np.arange(self.n, full.shape[0])])
        if self._ordering is not None:
            full = full[self._ordering][:, self._ordering].tocsc()
        self.lu = _host_superlu(full, pre_ordered=ordering is not None)

    def solve(self, rhs) -> np.ndarray:
        from ...solvers.sparse_direct import superlu_solve
        rhs = np.asarray(rhs)
        single = rhs.ndim == 1
        block = rhs.reshape(self.n, -1)
        padded = np.zeros((self.n + self.n_border, block.shape[1]), dtype=np.result_type(block, np.float64))
        padded[:self.n] = self.scale[:, None] * block
        if self._ordering is not None:
            padded = padded[self._ordering]
        if np.iscomplexobj(padded) and not self.complex and not np.any(padded.imag):
            padded = np.ascontiguousarray(padded.real)
        if np.iscomplexobj(padded) and not self.complex:   # a real factor: real and imaginary parts as two blocks
            count = padded.shape[1]
            parts = superlu_solve(self.lu, np.ascontiguousarray(np.concatenate([padded.real, padded.imag], axis=1)))
            parts = np.asarray(parts).reshape(padded.shape[0], 2 * count)
            solved = parts[:, :count] + 1j * parts[:, count:]
        else:
            solved = np.asarray(superlu_solve(self.lu, padded.astype(np.complex128 if self.complex else padded.dtype,
                                                                      copy=False))).reshape(padded.shape)
        if self._ordering is not None:
            solved[self._ordering] = solved.copy()
        result = self.scale[:, None] * solved[:self.n]
        return result[:, 0] if single else result


# ---- operators of one Bloch solve ----
def modal_operators(solver, label, what) -> tuple:
    """(K, M) host CSR of the pencil of the solver's last eigenfrequency solve (K: the stiffness the pencil read, with
    K_sigma / the tangent when prestressed); ValueError naming `what` for the pencils it does not model (piezoelectric,
    elastic PML, mechanical_loss_factor: complex or coupled modes) or before a solve."""
    if getattr(solver, 'eigen_solve', None) is None or getattr(solver, 'modal_mass', None) is None:
        raise ValueError(f'{label}: not solved yet: {what} needs an eigenfrequency (or optomechanics) study')
    if getattr(solver, 'piezoelectric', False):
        raise ValueError(f'{label}: {what} does not model a piezoelectric solid (its modes carry the potential)')
    system = solver.system
    if system.pml is not None:
        raise ValueError(f'{label}: {what} does not model an elastic PML (complex symmetric pencil)')
    if np.any(solver._loss_factors()):
        raise ValueError(f'{label}: {what} needs real material stiffness: a mechanical_loss_factor makes the pencil '
                         'complex (non-Hermitian)')
    stiffness = solver._pencil_stiffness(with_loads=True)
    if np.iscomplexobj(stiffness.data):
        raise ValueError(f'{label}: {what} needs a real symmetric stiffness, the pencil has a complex one')
    return stiffness.tocsr(), solver.modal_mass.tocsr()


def crossings(system, axis) -> tuple:
    """(n (3 n_dofs,) float64: the distance along `axis` between each vector unknown and its Bloch master in periods
    (0 / 1; along x of a slanted cell also shift / L of the y periods crossed), L [m] the cell period = the node extent
    along it); ValueError off a periodic axis or for a dof image no period apart."""
    bloch = system.bloch
    if bloch is None or not bloch.periodic[axis]:
        raise ValueError(f'axis {AXES[axis]} is not periodic')
    full = system.full
    bounds = full.mesh.bounds
    period = float(bounds[3 + axis] - bounds[axis])
    points = full.dof_points()
    offset = (points[:, axis] - points[bloch.master, axis]) / period
    slanted = np.zeros(offset.size)
    if axis == 0 and bloch.shift:
        slanted = np.rint((points[:, 1] - points[bloch.master, 1]) / bloch.extents[1]) * (bloch.shift / period)
    counts = np.rint(offset - slanted) + slanted
    worst = float(np.max(np.abs(offset - counts))) if offset.size else 0.0
    if worst > _CROSSING_TOLERANCE:
        raise ValueError(f'the Bloch images along {AXES[axis]} are no whole periods apart ({worst:.3g} L off)')
    return np.repeat(counts, 3), period


def commutator(matrix, counts, power):
    """CSR with entries (n_i - n_j)^power a_ij of a host sparse matrix (only those with n_i != n_j kept)."""
    import scipy.sparse
    coo = matrix.tocoo()
    difference = counts[coo.row] - counts[coo.col]
    keep = difference != 0.0
    return scipy.sparse.csr_matrix((coo.data[keep] * difference[keep] ** power, (coo.row[keep], coo.col[keep])),
                                   shape=matrix.shape)


class BandOperators:
    """The k-derivative pieces of one Bloch cell along a periodic axis: the period L, the free masters (columns) and P,
    the reduced A = P^H K P, B = P^H M P, the full K, M and the commutators [N, .] and [N, [N, .]] of both."""

    def __init__(self, solver, axis, stiffness, mass):
        from ...fem.dofs import bloch_prolongation
        system = solver.system
        self.axis = int(axis)
        counts, self.period = crossings(system, self.axis)
        self.wavenumber = float(system.bloch.wavenumbers[self.axis])
        self.columns, self.prolongation = bloch_prolongation(*system.bloch.vector_masters(), system.free)
        adjoint = self.prolongation.conj().T.tocsr()
        self.adjoint = adjoint
        self.stiffness, self.mass = stiffness, mass
        self.stiffness_reduced = (adjoint @ stiffness @ self.prolongation).tocsr()
        self.mass_reduced = (adjoint @ mass @ self.prolongation).tocsr()
        self.stiffness_1, self.mass_1 = commutator(stiffness, counts, 1), commutator(mass, counts, 1)
        self.stiffness_2, self.mass_2 = commutator(stiffness, counts, 2), commutator(mass, counts, 2)

    def mode(self, displacement) -> tuple:
        """(y full, x = y[columns], lambda = Rayleigh quotient, relative residual) of a solved mode, y^H M y = 1."""
        full = np.asarray(displacement).astype(np.complex128)
        norm = float(np.real(np.vdot(full, self.mass @ full)))
        if not norm > 0.0:
            raise ValueError('a mode without mass (zero displacement on the solid)')
        full = full / math.sqrt(norm)
        reduced = full[self.columns]
        stiff = self.stiffness_reduced @ reduced
        eigenvalue = float(np.real(np.vdot(reduced, stiff)))
        residual = stiff - eigenvalue * (self.mass_reduced @ reduced)
        scale = float(np.linalg.norm(stiff))
        return full, reduced, eigenvalue, (float(np.linalg.norm(residual)) / scale if scale > 0.0 else 0.0)

    def slope(self, full, eigenvalue) -> float:
        """lambda' = Re(j L y^H ([N, K] - lambda [N, M]) y) of a mode y (y^H M y = 1) [(rad/s)^2 m]."""
        form = np.vdot(full, self.stiffness_1 @ full) - eigenvalue * np.vdot(full, self.mass_1 @ full)
        return float(np.real(1j * self.period * form))

    def curvature(self, full, reduced, eigenvalue, slope, factor) -> float:
        """lambda'' of a mode (module header) with the bordered factor of [[A - lambda B, B x], [x^H B, 0]]."""
        period = self.period
        drive = (self.adjoint @ (1j * period * (self.stiffness_1 @ full - eigenvalue * (self.mass_1 @ full)))
                 - slope * (self.mass_reduced @ reduced))
        response = factor.solve(-drive)
        second = -period * period * (np.vdot(full, self.stiffness_2 @ full)
                                     - eigenvalue * np.vdot(full, self.mass_2 @ full))
        mass_slope = np.real(1j * period * np.vdot(full, self.mass_1 @ full))
        return float(np.real(second) - 2.0 * slope * mass_slope + 2.0 * np.real(np.vdot(drive, response)))

    def gap_bound(self, reduced, factor) -> float:
        """Upper bound of the gap |lambda_j - lambda| to the nearest other band: 1 / the B-norm growth ||T v|| / ||v||
        of the last of DEGENERACY_ITERATIONS inverse iterations T = (A - lambda B)^-1 on the B-complement of x (the
        bordered factor; ||T|| = 1 / that gap, so the growth never exceeds it and converges to it)."""
        mass = self.mass_reduced
        generator = np.random.default_rng(_SEED)
        vector = generator.standard_normal(reduced.size) + 1j * generator.standard_normal(reduced.size)
        vector = vector - reduced * np.vdot(mass @ reduced, vector)
        norm = math.sqrt(max(float(np.real(np.vdot(vector, mass @ vector))), 0.0))
        growth = 0.0
        for _ in range(DEGENERACY_ITERATIONS):
            if not norm > 0.0:
                return math.inf
            image = factor.solve(mass @ (vector / norm))
            vector = image
            growth = norm = math.sqrt(max(float(np.real(np.vdot(image, mass @ image))), 0.0))
        return 1.0 / growth if growth > 0.0 else math.inf


def _derivatives(eigenvalue, slope, second) -> tuple:
    """(v_g, omega'', beta2) of lambda and its derivatives (module header)."""
    omega = math.sqrt(eigenvalue)
    velocity = slope / (2.0 * omega)
    curvature = (second - 2.0 * velocity * velocity) / (2.0 * omega)
    beta2 = -curvature / velocity ** 3 if velocity != 0.0 else math.nan
    return velocity, curvature, beta2


def band_rows(solver, axis, tolerance, label) -> tuple:
    """([[number, f, k, v_g, omega'', beta2, relative gap]] per resonance of solver.eigen_solve, warnings)."""
    system = solver.system
    if system.bloch is None:
        raise ValueError(f'{label}: band_dispersion needs a Bloch cell (periodic axes)')
    stiffness, mass = modal_operators(solver, label, 'band_dispersion')
    try:
        operators = BandOperators(solver, axis, stiffness, mass)
    except ValueError as exc:
        raise ValueError(f'{label}: band_dispersion: {exc}') from None
    resonances = list(solver.eigen_solve.resonances)
    damped = [number for number, resonance in enumerate(resonances, start=1) if resonance.frequency_imag]
    if damped:
        raise ValueError(f"{label}: band_dispersion needs undamped modes; resonance(s) {', '.join(map(str, damped))} "
                         'are complex')
    modes = [operators.mode(resonance.displacement) for resonance in resonances]
    ordering = system.cell_order(operators.prolongation)
    eigenvalues = np.array([mode[2] for mode in modes])
    warnings = []
    rows = []
    for index, (resonance, (full, reduced, eigenvalue, residual)) in enumerate(zip(resonances, modes)):
        number = index + 1
        if residual > RESIDUAL_LIMIT:
            raise ValueError(f'{label}: band_dispersion: resonance {number} has a relative residual {residual:.3g} on '
                             'the pencil read now (the stiffness or the holds changed since the eigenfrequency solve)')
        if residual > RESIDUAL_WARNING:
            warnings.append(f'resonance {number}: eigen residual {residual:.3g}: its band derivatives are only as '
                            'exact as the mode (tighten the eigen tolerance)')
        if not eigenvalue > 0.0:
            raise ValueError(f'{label}: band_dispersion: resonance {number} has omega^2 = {eigenvalue:.6g} <= 0 (a '
                             'rigid or unstable mode)')
        others = np.delete(eigenvalues, index)
        listed_gap = float(np.min(np.abs(others - eigenvalue))) / eigenvalue if others.size else math.inf
        slope = operators.slope(full, eigenvalue)
        row_head = [number, resonance.frequency, operators.wavenumber]
        if listed_gap < tolerance:
            partner = int(np.argmin(np.abs(eigenvalues - eigenvalue) + np.where(np.arange(len(modes)) == index,
                                                                                np.inf, 0.0))) + 1
            warnings.append(f'resonances {number} and {partner} are degenerate (relative gap {listed_gap:.3g} < '
                            f'{tolerance:g}): no derivative of one band alone, NaN')
            rows.append(row_head + [math.nan, math.nan, math.nan, listed_gap])
            continue
        operator = (operators.stiffness_reduced - eigenvalue * operators.mass_reduced).tocsr()
        try:
            factor = BorderedFactor(operator, operators.mass_reduced @ reduced, ordering)
        except RuntimeError:
            warnings.append(f'resonance {number}: the bordered pencil is exactly singular (a degenerate partner not '
                            'among the listed modes): NaN')
            rows.append(row_head + [math.nan, math.nan, math.nan, 0.0])
            continue
        gap = min(listed_gap, operators.gap_bound(reduced, factor) / eigenvalue)
        if gap < tolerance:
            warnings.append(f'resonance {number}: another band lies within a relative gap {gap:.3g} < {tolerance:g} '
                            '(not among the listed modes): no derivative of one band alone, NaN')
            rows.append(row_head + [math.nan, math.nan, math.nan, gap])
            continue
        second = operators.curvature(full, reduced, eigenvalue, slope, factor)
        rows.append(row_head + [*_derivatives(eigenvalue, slope, second), gap])
    for row, resonance in zip(rows, resonances):
        row.append(math.nan if resonance.band is None else resonance.band)
    return rows, warnings


def group_velocities(solver, axis, displacements) -> list:
    """v_g [m/s] along `axis` of solved modes (full displacement vectors) of the solver's Bloch cell: lambda' / (2
    omega) without a factor (module header)."""
    stiffness, mass = modal_operators(solver, solver._label(), 'the group velocity')
    operators = BandOperators(solver, axis, stiffness, mass)
    velocities = []
    for displacement in displacements:
        full, _, eigenvalue, _ = operators.mode(displacement)
        velocities.append(operators.slope(full, eigenvalue) / (2.0 * math.sqrt(eigenvalue)))
    return velocities


class BandDispersion:
    """Runtime of one band_dispersion feature: the periodic axis (0 / 1 / 2), the degeneracy tolerance and the rows of
    the last eigenfrequency solve (evaluated on the first result read, kept while that solve is the solver's)."""

    def __init__(self, name, axis, tolerance=DEFAULT_DEGENERACY_TOLERANCE):
        if axis not in AXES:
            raise ValueError(f"band_dispersion '{name}': axis must be one of {', '.join(AXES)}, got {axis!r}")
        tolerance = float(tolerance)
        if not (tolerance >= 0.0 and math.isfinite(tolerance)):
            raise ValueError(f"band_dispersion '{name}': degeneracy_tolerance must be finite and >= 0, got "
                             f'{tolerance!r}')
        self.name = name
        self.axis = AXES.index(axis)
        self.tolerance = tolerance
        self._kept = None   # (ModalSolve, rows, warnings)

    def rows(self, solver) -> tuple:
        """(rows, warnings) of solver.eigen_solve (cached per solve)."""
        solve = getattr(solver, 'eigen_solve', None)
        if self._kept is not None and self._kept[0] is solve:
            return self._kept[1], self._kept[2]
        rows, warnings = band_rows(solver, self.axis, self.tolerance, f"{solver._label()} band_dispersion "
                                                                     f"'{self.name}'")
        self._kept = (solve, rows, warnings)
        return rows, warnings

    def table(self, solver) -> dict:
        """'table' result (TABLE_COLUMNS) with the extras axis, period [m], degeneracy_tolerance, warnings and
        selected_resonance."""
        rows, warnings = self.rows(solver)
        bounds = solver.system.full.mesh.bounds
        return {'kind': 'table', 'columns': list(TABLE_COLUMNS), 'units': list(TABLE_UNITS), 'rows': rows,
                'axis': AXES[self.axis], 'period': float(bounds[3 + self.axis] - bounds[self.axis]),
                'degeneracy_tolerance': self.tolerance, 'warnings': list(warnings),
                'selected_resonance': getattr(solver, 'selected_resonance', None)}
