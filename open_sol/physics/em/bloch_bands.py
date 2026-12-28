"""Bands of a frequency-domain Maxwell solver on a tensor mesh at many Bloch vectors from full eigen solves at a few of
them (`bloch_band_sweep`; solvers.bloch_basis), the eigenproblem at any Bloch vector from one assembled operator
(`BlochPencil`), and the runtimes of the features bloch_bands / bloch_band_curves (`BandDiagram`, `BandCurves`). Host
numpy / scipy; the full solves run on the solver's eigen solver (SuperLU, cuDSS, ...)."""
# Pencil. The solver assembles A = k_t^2 M - L once, at its wavelength setting omega_t (k_t = omega_t / c0; dispersion
# and PML stretch frozen there, as solve_eigenfrequencies does). A band is L(k) u = lambda M u, lambda = (omega / c0)^2,
# omega = c0 sqrt(lambda) on the principal branch. Only live unknowns take part: an identity row has M = 0.
#
# Bloch vector. F(r + L) = F(r) exp(-j k L) is applied where an entry (row, column) reaches over the end of a periodic
# axis: a forward difference on the last cell reads the first one times e^{-j k L}, a backward one on the first cell
# reads the last one times e^{+j k L}. Every operator here reaches one cell at most, so with >= 3 cells along the axis
# an entry crosses the end in one way only, and all terms summed in it carry the same phase:
#     A(k)_mn = A(0)_mn exp(-j sum_a w_a k_a L_a),   w_a = +1 (row last, column first), -1 (row first, column last), 0,
# also for the diagonal (over the end and back: w = 0), the images of a mirror along another axis (they keep the index
# along a) and the eps_xy / gyration couplings. So A at any k is A at the assembled k with its wrap entries rewritten:
# no material pass, no sparse product, no change of the solver. With 1 or 2 cells an entry holds terms of different
# phase: k along such an axis stays the assembled one.
#
# Phase of the unknowns. For P = diag exp(-j (k' - k) . r) an entry of P^H A(k') P is A(k)_mn exp(-j (k' - k) . (r_n +
# w L - r_m)): r_n + w L is the image of n next to m, so the exponent is of the order of a cell, over the end as
# anywhere else. Any positions in one period do; the true Yee positions make the periodic parts the smoothest.
#
# Hermitian. A row of the differences is divided by its cell volume, so diag(V) A is Hermitian, not A, on a graded mesh
# (V: dual volumes, half on the normal E of an antisymmetric plane). Without loss and PML (measured, not guessed from
# settings) diag(V) L and diag(V) M go to solve_bands as a Hermitian pencil, else L and M as a general one.
#
# Faint loss. Transparent materials (loss tangents up to LOSSLESS_TANGENT, no PML) leave a small anti-Hermitian part.
# The pencil then holds the Hermitian part, H = (V A + (V A)^H) / 2 and Re M, and faint_loss adds the rest N = V A - H
# and Im M to each band by first-order perturbation, with L = k_t^2 M - A and the left vector u:
#     d lambda = [j (k_t^2 - lambda) u^H V Im M u - u^H N u] / (u^H V Re M u).
#
# k = 2 pi m / L. The widths are float32, so the meshed period differs from the model's by ~1e-7 and k = 2 pi / a misses
# the zone centre by a phase of that size: enough for a lowest band of tiny omega that the full solve drops as static.
# Phases within PHASE_SNAP of 2 pi m are therefore set to it (omega moves by ~1e-7 of c0 / L at most).
#
# Which modes the full solves return. solve_resonances drops static fields (|omega| ~ 0), PML modes and modes outside a
# resonance region, and returns the modes nearest omega_t in omega, while solve_bands counts them by |lambda -
# lambda_t|. Within R = the largest |omega - omega_t| returned nothing is missing, so all lambda within R (2 omega_t -
# R) / c0^2 are known (R >= omega_t: every omega below omega_t + R), up to info['complete_distance'] where a search left
# a gap: a wanted band beyond that asks for more modes; beyond a gap above the target (2D, PML modes) it only warns.
#  - zone centre, 2D: the uniform field solves L u = 0 exactly. It is the omega = 0 end of the lowest band, which the
#    neighbouring k do have, so it is added to the exact modes (omega = 0) when the cell is closed (no PML).
#  - zone centre, 3D: the ends of the two lowest bands lie in the null space of all static gradients, where no eigen
#    solve can tell them apart. They stay out, the next bands take their place, and a warning says so.
#  - other gradients (3D) never leave a full solve: the squared Cayley map sends them to 0, where they are dropped.
#    Phase-shifted modes are not quite free of them. Most Ritz pairs that this causes are no eigenpairs, and solve_bands
#    skips them; but on a path that turns (or in a uniform region) the basis can hold a gradient itself, which is an
#    eigenpair with omega = 0 and takes the place of a band once omega = 0 is among the wanted ones. Such a Bloch vector
#    gets a full solve after the sweep (_replace_statics).
#  - PML and region: the basis holds modes that passed the filter, so a reduced k gives the continuation of such modes,
#    also where the full solve would drop them. They are kept (a band does not end within a path because its PML share
#    passes 0.5), their shares are reported and a warning counts them.
import math
import time
from dataclasses import dataclass, field, replace
from typing import Protocol, runtime_checkable

import numpy as np

from ...core.constants import C0
from ...solvers.bloch_basis import BlochBands, solve_bands
from .faint_loss import first_order_shifts
from .materials import LOSSLESS_TANGENT
from .eigenfrequency import (PML_RESONANCE_FRACTION, REGION_COLUMN, STATIC_RELATIVE_K2, _PencilMass, q_factor_of,
                             solve_resonances)

# relative residual ||L u - lambda M u|| / (|lambda| ||M u||). Hermitian: the error of lambda is residual^2 / (relative
# distance to the bands outside the basis), 1e-8 .. 1e-6 at 1e-4, half of it in omega. With loss or PML it is of first
# order (x the condition number of the band): 1e-6 gives ~1e-6
HERMITIAN_TOLERANCE = 1e-4
GENERAL_TOLERANCE = 1e-6
MIN_EXTRA_MODES = 4         # default modes per full solve beyond n_bands: at least this, else half of n_bands
MAX_ENLARGEMENTS = 2        # doublings of the modes asked for when a wanted band may be missing (kept for later solves)
MIN_WRAP_CELLS = 3          # cells along a periodic axis from which an entry has one phase
PHASE_SNAP = 1e-6           # rad: phases k L this near to a multiple of 2 pi are set to it
ASYMMETRY = 1e-12           # row sums of |diag(V) A - (diag(V) A)^H| over those of |diag(V) A| of a Hermitian pencil
STATIC_RESIDUAL = 1e-8      # ||L 1|| over k_t^2 ||M 1|| of a static uniform field
STATIC_OMEGA = 1e-6         # Re omega / omega_t below which a band is the omega = 0 end (round-off: ~1e-8): it has no
                            # wavelength and no Q
# full solves of a path before it is solved (progress, estimates): a guess. The corners, and about two more inside each
# segment, where the modes of the corners do not reach far enough; at most half of the Bloch vectors
SOLVES_PER_SEGMENT_GUESS = 3


@runtime_checkable
class BlochPencilSolver(Protocol):
    """A frequency-domain solver that a band sweep can run on."""

    def bloch_pencil(self):
        """BlochPencil of the current materials at the wavelength setting; the solver stays as it is."""


def yee_axis_positions(cell_widths):
    """Per axis (cell centres, hi faces) [m] from the lo corner of the grid."""
    positions = []
    for widths in cell_widths:
        widths = np.asarray(widths, dtype=np.float64)
        faces = np.cumsum(widths)
        positions.append((faces - 0.5 * widths, faces))
    return positions


def live_block(operator, live):
    """operator[live][:, live] of a host CSR and sorted int unknowns `live` (all of them: the operator itself);
    ValueError when a live row reaches a dropped unknown."""
    if live.size == operator.shape[0]:
        return operator
    rows = operator.tocsr()[live]
    block = rows[:, live].tocsr()
    if np.count_nonzero(block.data) != np.count_nonzero(rows.data):
        raise ValueError('Bloch pencil: live unknowns are coupled to unknowns without mass, which cannot be dropped')
    return block


class BlochPencil:
    """L(k) u = lambda M u, lambda = (omega / c0)^2, of a solver's n live unknowns at any Bloch vector k (d,) [rad/m]
    (module header): `mass` (n,) complex, `volumes` (n,) relative dual volumes, `positions` (n, d) [m], `target`
    lambda_t, `hermitian` (measured; a faint loss is split off: `loss`, None without one). `at` and `full_solve`
    share one matrix: a new k costs the wrap entries only."""

    def __init__(self, operator, mass, volumes, omega, *, cells, positions, grid_shape, periodic, periods, phases,
                 energy_weights, in_window, has_pml, search, field_of=None):
        """operator = A (n, n) host CSR (copied) assembled at omega [rad/s] with the wrap phases k L `phases` (d,)
        [rad]; cells (n, d) grid indices on a grid of grid_shape, periodic (d,) bool, periods (d,) meshed lengths [m];
        energy_weights, in_window (n,) and search (keywords) for eigenfrequency.solve_resonances; field_of(vector (n,))
        -> the solver's field, None: the vector."""
        self.mass = np.asarray(mass, dtype=np.complex128)
        self.n_unknowns = self.mass.size
        self.volumes = np.asarray(volumes, dtype=np.float64) / float(np.mean(volumes))
        self.omega = float(omega)
        self.target = (self.omega / C0) ** 2
        self.positions = np.asarray(positions, dtype=np.float64)
        self.periodic = np.asarray(periodic, dtype=bool)
        self.periods = np.asarray(periods, dtype=np.float64)
        self.energy_weights = np.asarray(energy_weights, dtype=np.float64)
        self.in_window = np.asarray(in_window, dtype=bool)
        self.has_pml = bool(has_pml)
        self.search = dict(search)
        self.field_of = field_of
        self.dimensions = len(grid_shape)
        # periodic axes too thin for a phase per entry: k stays the assembled one
        self.fixed_axes = self.periodic & (np.asarray(grid_shape) < MIN_WRAP_CELLS)
        self._assembled_phases = np.where(self.periodic, np.asarray(phases, dtype=np.float64), 0.0)
        if (operator.shape != (self.n_unknowns,) * 2 or self.positions.shape != (self.n_unknowns, self.dimensions)
                or np.shape(cells) != self.positions.shape):
            raise ValueError(f'BlochPencil: operator {operator.shape}, positions {self.positions.shape} and cells '
                             f'{np.shape(cells)} do not fit {self.n_unknowns} unknowns in {self.dimensions} dimensions')
        if np.any(self.mass == 0.0):
            raise ValueError('BlochPencil: unknowns without mass: drop them first')

        self.matrix = operator.tocsr().astype(np.complex128)   # a copy: its wrap entries are rewritten per k
        self.matrix.sum_duplicates()   # canonical now, so that no later sort moves its entries
        self.hermitian, self.loss = self._is_hermitian(), None
        lossy = None if self.hermitian or self.has_pml else self._split_faint_loss()
        self._wrap_entries, self._windings, self._wrap_values = self._wraps(self.matrix, np.asarray(cells), grid_shape)
        if lossy is not None:
            self.loss = (lossy, *self._wraps(lossy, np.asarray(cells), grid_shape))
        self._phases = None   # of the wrap entries now in the matrix
        self._shifted_mass = (self.target * self.mass)[:, None]
        self._product = _PencilMass(diagonal=None, matrix=self.matrix)   # threaded above a size, on views of the matrix
        blocks = self._product._row_blocks
        if blocks is not None and not all(np.may_share_memory(rows.data, self.matrix.data) for _, _, rows in blocks):
            raise RuntimeError('BlochPencil: the row blocks of the matrix product are copies: they would keep the wrap '
                               'phases of the first Bloch vector')

    def _wraps(self, matrix, cells, grid_shape):
        """(entries (m,) of the data of a CSR matrix at the assembled Bloch vector that cross the end of a periodic
        axis, their windings w (m, d) float64, their values at k = 0 along the axes that are not fixed)."""
        entries, windings = self._entry_windings(matrix, cells, grid_shape)
        return entries, windings, matrix.data[entries] * np.exp(1j * (windings @ self._assembled_phases))

    def _entry_windings(self, matrix, cells, grid_shape):
        """(entries (m,) of matrix.data that cross the end of a periodic axis, windings w (m, d) float64)."""
        rows = np.repeat(np.arange(self.n_unknowns), np.diff(matrix.indptr))
        windings = np.zeros((matrix.nnz, self.dimensions), dtype=np.int8)
        for axis, count in enumerate(grid_shape):
            index = cells[:, axis].astype(np.int32)
            step = index[matrix.indices] - index[rows]
            if self.periodic[axis] and not self.fixed_axes[axis]:
                around = np.abs(step) == count - 1
                windings[around, axis] = -np.sign(step[around])   # last row, first column: step < 0, w = +1
                step[around] = 0
            if np.max(np.abs(step), initial=0) > 1:
                raise ValueError(f'BlochPencil: the operator reaches more than one cell along axis {axis}, so the '
                                 'Bloch phase of its entries is unknown')
        entries = np.flatnonzero(windings.any(axis=1))
        return entries, windings[entries].astype(np.float64)

    def _is_hermitian(self) -> bool:
        """Whether M is real and positive and diag(V) A Hermitian to rounding, at the assembled Bloch vector (the wrap
        phases keep it at any other)."""
        if np.any(self.mass.imag != 0.0) or not np.all(self.mass.real > 0.0):
            return False
        weighted = self.matrix.copy()
        weighted.data *= np.repeat(self.volumes, np.diff(weighted.indptr))
        remainder = weighted - weighted.conj().T.tocsr()
        sizes, deviations = (np.asarray(abs(part).sum(axis=1)).ravel() for part in (weighted, remainder))
        return bool(np.all(deviations <= ASYMMETRY * sizes))

    def _split_faint_loss(self):
        """The CSR anti-Hermitian part N of diag(V) A when it and Im M are a faint loss (module header): the matrix, the
        mass and `hermitian` then are those of the lossless pencil and `mass_loss` (n,) is V Im M; None otherwise."""
        if np.any(np.abs(self.mass.imag) > LOSSLESS_TANGENT * self.mass.real):   # also a negative Re M
            return None
        scale = scipy_diagonal(self.volumes)
        weighted = (scale @ self.matrix).tocsr()
        adjoint = weighted.conj().T.tocsr()
        hermitian, rest = (0.5 * (weighted + adjoint)).tocsr(), (0.5 * (weighted - adjoint)).tocsr()
        sizes, deviations = (np.asarray(abs(part).sum(axis=1)).ravel() for part in (weighted, rest))
        if np.any(deviations > LOSSLESS_TANGENT * sizes):
            return None
        self.matrix = (scipy_diagonal(1.0 / self.volumes) @ hermitian).tocsr()
        self.matrix.sum_duplicates()
        rest.sum_duplicates()
        self.mass_loss, self.mass = self.volumes * self.mass.imag, self.mass.real.astype(np.complex128)
        self.hermitian = True
        return rest

    def faint_loss(self, wave_vector, eigenvalues, vectors):
        """The (m,) lambda with the split-off loss, to first order, of the bands with the real lambda and vectors (n, m)
        at one Bloch vector; the eigenvalues themselves without such a loss. nan stays nan."""
        if self.loss is None or not np.isfinite(eigenvalues).all():
            return eigenvalues
        matrix, entries, windings, values = self.loss
        phases = np.asarray(wave_vector, dtype=np.float64) * self.periods
        matrix.data[entries] = values * np.exp(-1j * (windings @ phases))
        values, left = np.asarray(eigenvalues).real, vectors.conj().T
        change = 1j * (left @ (self.mass_loss[:, None] * vectors)) * (self.target - values) - left @ (matrix @ vectors)
        shifts, _ = first_order_shifts(values, left @ (self.band_mass()[:, None] * vectors), change)
        return values + shifts

    def checked_wave_vectors(self, wave_vectors):
        """(nk, d) float64 [rad/m] of real Bloch vectors, phases next to 2 pi m set to it (module header); ValueError
        for a component that this grid cannot take."""
        if np.iscomplexobj(wave_vectors):
            raise ValueError('Bloch band sweep: complex wave vectors (evanescent waves) are not possible')
        wave_vectors = np.asarray(wave_vectors, dtype=np.float64)
        if (wave_vectors.ndim != 2 or wave_vectors.shape[0] == 0 or wave_vectors.shape[1] != self.dimensions
                or not np.isfinite(wave_vectors).all()):
            raise ValueError(f'Bloch band sweep: wave vectors must be finite, shape (nk, {self.dimensions}), got shape '
                             f'{wave_vectors.shape}')
        phases = wave_vectors * self.periods
        for axis, name in enumerate('xyz'[:self.dimensions]):
            if not self.periodic[axis] and np.any(phases[:, axis] != 0.0):
                raise ValueError(f'Bloch band sweep: k{name} != 0 needs periodic {name} faces')
            if self.fixed_axes[axis]:
                assembled = self._assembled_phases[axis]
                if np.any(np.abs(phases[:, axis] - assembled) > PHASE_SNAP):
                    raise ValueError(f'Bloch band sweep: k{name} can only change with at least {MIN_WRAP_CELLS} cells '
                                     f'along {name}; it is {assembled / self.periods[axis]:.6g} rad/m in the solver')
                phases[:, axis] = assembled
        return self._snapped(phases) / self.periods

    @staticmethod
    def _snapped(phases):
        """The phases [rad], those within PHASE_SNAP of a multiple of 2 pi set to it."""
        nearest = 2.0 * math.pi * np.round(phases / (2.0 * math.pi))
        return np.where(np.abs(phases - nearest) <= PHASE_SNAP, nearest, phases)

    def at(self, wave_vector):
        """A(k) = k_t^2 M - L(k), (n, n) CSR: the one matrix of this pencil, overwritten by the next Bloch vector."""
        phases = np.asarray(wave_vector, dtype=np.float64) * self.periods
        if self._phases is None or np.any(phases != self._phases):
            self.matrix.data[self._wrap_entries] = self._wrap_values * np.exp(-1j * (self._windings @ phases))
            self._phases = phases
        return self.matrix

    def apply(self, wave_vector, vectors):
        """L(k) V of V (n, m); hermitian: diag(volumes) L(k) V."""
        self.at(wave_vector)
        image = self._shifted_mass * vectors - self._product.times(np.ascontiguousarray(vectors))
        if self.hermitian:
            image *= self.volumes[:, None]
        return image

    def band_mass(self):
        """The (n,) mass that belongs to `apply`: volumes x M, real (hermitian), else M."""
        return self.volumes * self.mass.real if self.hermitian else self.mass

    def phase_factors(self, difference):
        """(n,) exp(-j difference . r) at the position r of every unknown."""
        return np.exp(-1j * (self.positions @ difference))

    def is_zone_centre(self, wave_vector) -> bool:
        """Whether every wrap phase is a multiple of 2 pi (after checked_wave_vectors)."""
        remainder = np.remainder(np.asarray(wave_vector) * self.periods + math.pi, 2.0 * math.pi) - math.pi
        return bool(np.all(np.abs(remainder) <= PHASE_SNAP))

    def static_mode(self, wave_vector):
        """(n,) uniform field when it solves L(k) u = 0 (module header "zone centre, 2D"), else None."""
        if self.dimensions != 2 or self.has_pml or not self.is_zone_centre(wave_vector):
            return None
        uniform = np.ones(self.n_unknowns, dtype=np.complex128)
        image = self.apply(wave_vector, uniform[:, None])
        scale = self.target * np.linalg.norm(self.band_mass())
        return uniform if np.linalg.norm(image) <= STATIC_RESIDUAL * scale else None

    def full_solve(self, wave_vector, n_resonances):
        """eigenfrequency.EigenSolve of the n_resonances resonances nearest omega_t at one Bloch vector (`field` = the
        live unknowns). Its factor is an LU at every k, also where k = 0 would allow an LDL^T: the symmetric searches
        stop at 1e-6 and polish the eigenvalues only, while the basis needs converged vectors."""
        return solve_resonances(self.at(wave_vector), self.mass, self.omega, self.energy_weights, self.in_window,
                                n_resonances, **self.search)

    def shares(self, vectors):
        """(PML shares (m,), region shares (m,) or None) of |u|^2 x the energy weights, the measures of the filter of
        solve_resonances."""
        energies = self.energy_weights[:, None] * (vectors.real ** 2 + vectors.imag ** 2)
        totals = energies.sum(axis=0)
        in_region = self.search.get('in_region')
        return (1.0 - energies[self.in_window].sum(axis=0) / totals,
                None if in_region is None else energies[in_region].sum(axis=0) / totals)

    def fields(self, vectors):
        """(m, ...) fields as in Resonance.field (1 real at the largest |u|) of the columns of vectors (n, m)."""
        fields = []
        for vector in vectors.T:
            vector = vector / vector[np.argmax(np.abs(vector))]
            fields.append(vector if self.field_of is None else self.field_of(vector))
        return np.stack(fields)


def scipy_diagonal(values):
    """Sparse CSR diagonal matrix of values (n,)."""
    import scipy.sparse
    return scipy.sparse.diags(values, 0, format='csr')


@dataclass(frozen=True, eq=False)
class BlochBandSweep:
    """Bands of nk Bloch vectors: `wave_vectors` (nk, d) [rad/m] as solved, `omega` (nk, n_bands) complex rad/s (Im > 0
    decays), the bands nearest the target in omega^2, ascending by Re omega^2 (nan: not found); `residuals` of the same
    shape, relative, of the eigenvalue omega^2; `exact` (nk,) solved by the full solver; `converged` (nk,) residuals
    within `tolerance`; `warnings` texts; `pml_shares` and `region_shares` (nk, n_bands) of the energy, None without a
    PML / a resonance region; seconds of the full solves and of the rest; `target_omega` [rad/s]. `vectors(index)` needs
    the basis and the pencil, which the object keeps alive (`without_vectors()` does not)."""
    wave_vectors: np.ndarray
    omega: np.ndarray
    residuals: np.ndarray
    exact: np.ndarray
    converged: np.ndarray
    warnings: list
    hermitian: bool
    tolerance: float
    basis_size: int
    exact_seconds: float
    reduced_seconds: float
    pml_shares: np.ndarray | None
    region_shares: np.ndarray | None
    target_omega: float
    _fields: object = field(repr=False)

    @property
    def n_exact(self) -> int:
        """Bloch vectors solved by the full solver."""
        return int(np.count_nonzero(self.exact))

    def vectors(self, index):
        """(n_bands, ...) complex128 fields of the bands at wave_vectors[index], each in the form of Resonance.field
        (em_fdfd_ez / _hz: (nx, ny); em_fdfd_3d: its live unknowns); ValueError where a band was not found."""
        if self._fields is None:
            raise ValueError('Bloch band sweep: its modes were not kept (without_vectors)')
        if not 0 <= index < len(self.exact):
            raise IndexError(f'Bloch vector {index} of {len(self.exact)}')
        return self._fields(int(index))

    def without_vectors(self):
        """Copy that holds the numbers only, so that the basis and the pencil can go."""
        return replace(self, _fields=None)


class _FullSolves:
    """exact_modes of solve_bands by BlochPencil.full_solve, its seconds and warnings."""

    def __init__(self, pencil, wave_vectors, n_bands, extra_modes):
        self.pencil, self.wave_vectors, self.n_bands = pencil, wave_vectors, n_bands
        self.requested = n_bands + extra_modes
        self.seconds = 0.0
        self.count = 0       # solved Bloch vectors
        self.warnings = {}   # text -> Bloch vector indices

    def __call__(self, index):
        started = time.perf_counter()
        found = self._modes(index)
        self.seconds += time.perf_counter() - started
        self.count += 1
        return found

    def _modes(self, index):
        """(lambda (m,), modes (n, m)), nearest the target first."""
        pencil, wave_vector = self.pencil, self.wave_vectors[index]
        static = pencil.static_mode(wave_vector)
        for enlargement in range(MAX_ENLARGEMENTS + 1):
            solve = pencil.full_solve(wave_vector, self.requested)
            omegas = np.array([resonance.omega for resonance in solve.resonances], dtype=np.complex128)
            values = (omegas / C0) ** 2
            if static is not None:
                values = np.append(values, 0.0)
            if values.size < self.n_bands:
                notes = '; '.join(solve.info['warnings'])
                raise ValueError(f'Bloch band sweep: the full solve at {self._name(index)} found {values.size} of the '
                                 f'{self.n_bands} bands wanted: lower the number of bands or move the target '
                                 f'wavelength nearer to them ({notes})')
            distances = np.abs(values - pencil.target)
            order = np.argsort(distances, kind='stable')
            # fewer than asked for: solve_resonances widened its search already, and says so
            farthest = distances[order[self.n_bands - 1]]
            gap = farthest > (1.0 + 1e-9) * solve.info['complete_distance']
            complete = (omegas.size < self.requested
                        or (farthest <= (1.0 + 1e-9) * self._known_distance(omegas)
                            and not (gap and solve.info['gap_side'] == 'below')))
            if complete or enlargement == MAX_ENLARGEMENTS:
                break
            self.requested *= 2
        for text in solve.info['warnings']:
            if gap or text != solve.info['gap_warning']:   # a gap beyond the wanted bands concerns the extra modes only
                self.warnings.setdefault(text, []).append(index)
        if gap or not complete:
            self.warnings.setdefault(f'the {self.requested} resonances found do not reach far enough to be sure of the '
                                     f'{self.n_bands} bands nearest the target: bands may be missing', []).append(index)
        modes = [resonance.field for resonance in solve.resonances] + ([] if static is None else [static])
        return values[order], np.stack([modes[column] for column in order], axis=1)

    def _known_distance(self, omegas):
        """|lambda - lambda_t| up to which no resonance is missing among `omegas`, gaps aside (module header)."""
        omega_target = self.pencil.omega
        reach = float(np.max(np.abs(omegas - omega_target)))
        if reach < omega_target:
            return reach * (2.0 * omega_target - reach) / C0 ** 2
        # all of the half plane Re omega >= 0 within reach; a real spectrum: every omega < omega_target + reach
        return reach * (2.0 * omega_target + reach if self.pencil.hermitian else reach) / C0 ** 2

    def _name(self, index):
        components = ', '.join(f'{value:.6g}' for value in self.wave_vectors[index])
        return f'Bloch vector {index} (k = ({components}) rad/m)'

    def warning_texts(self):
        return [f"full solve at Bloch vector{'s' if len(indices) > 1 else ''} {', '.join(map(str, indices))}: {text}"
                for text, indices in self.warnings.items()]


def default_extra_modes(n_bands) -> int:
    """Modes per full solve beyond n_bands: half of n_bands, at least MIN_EXTRA_MODES."""
    return max(MIN_EXTRA_MODES, (int(n_bands) + 1) // 2)


def full_solves_guess(n_vectors, n_segments, max_exact=None) -> int:
    """Full solves expected on a path of n_vectors Bloch vectors with n_segments straight parts (see
    SOLVES_PER_SEGMENT_GUESS)."""
    guess = min(max(2, (n_vectors + 1) // 2), 1 + SOLVES_PER_SEGMENT_GUESS * n_segments)
    return max(1, min(guess, n_vectors, n_vectors if max_exact is None else max_exact))


def bloch_band_sweep(solver, wave_vectors, n_bands, *, per_period=False, tolerance=None, extra_modes=None,
                     max_exact=None, checkpoint=None) -> BlochBandSweep:
    """The n_bands bands nearest the wavelength setting of `solver` (a BlochPencilSolver: em_fdfd_ez, em_fdfd_hz and
    em_fdfd_3d on tensor meshes) at every Bloch vector of wave_vectors (nk, d) [rad/m] (per_period: in units of 2 pi /
    meshed period of each axis), best in the order of a path: full solves at a few of them, Rayleigh-Ritz in their span
    at the others (solvers.bloch_basis).

    tolerance: relative residual of the eigenvalue omega^2 that every band meets (None: HERMITIAN_TOLERANCE without loss
    and PML, else GENERAL_TOLERANCE); extra_modes: modes per full solve beyond n_bands (None: half of n_bands, at least
    MIN_EXTRA_MODES): a band known to no neighbouring full solve is missed without a sign, and more modes make the basis
    better; max_exact: limit of the full solves (None: none), above it a warning and `converged` False;
    checkpoint(full solves done): called between the steps, cancels by raising.

    The Bloch vector of the solver does not matter and the sweep changes nothing in it: system, factors and fields stay
    (a system that was out of date is assembled, as the next solve would). ValueError when a full solve finds fewer than
    n_bands bands."""
    if not isinstance(solver, BlochPencilSolver):
        raise NotImplementedError(f'Bloch band sweep: {type(solver).__name__} has no Bloch pencil; em_fdfd_ez, '
                                  'em_fdfd_hz and em_fdfd_3d have one on tensor meshes')
    n_bands = _count(n_bands, 'n_bands', 1)
    extra_modes = default_extra_modes(n_bands) if extra_modes is None else _count(extra_modes, 'extra_modes', 0)
    started = time.perf_counter()
    pencil = solver.bloch_pencil()
    if per_period:
        wave_vectors = 2.0 * math.pi * np.asarray(wave_vectors) / pencil.periods
    wave_vectors = pencil.checked_wave_vectors(wave_vectors)
    if tolerance is None:
        tolerance = HERMITIAN_TOLERANCE if pencil.hermitian else GENERAL_TOLERANCE
    full_solves = _FullSolves(pencil, wave_vectors, n_bands, extra_modes)
    step = None if checkpoint is None else lambda: checkpoint(full_solves.count)
    bands = solve_bands(wave_vectors, lambda index, vectors: pencil.apply(wave_vectors[index], vectors),
                        pencil.band_mass(), full_solves,
                        lambda index, reference: pencil.phase_factors(wave_vectors[index] - wave_vectors[reference]),
                        n_bands, pencil.target, tolerance=tolerance, hermitian=pencil.hermitian, max_exact=max_exact,
                        checkpoint=step)
    bands = _replace_statics(pencil, wave_vectors, full_solves, bands, tolerance, max_exact, step)
    warnings = full_solves.warning_texts() + list(bands.warnings)
    warnings += _static_warnings(pencil, wave_vectors, bands.eigenvalues)
    pml_shares, region_shares, share_warnings = _band_shares(pencil, bands, step)
    eigenvalues = bands.eigenvalues.astype(np.complex128)
    if pencil.loss is not None:
        for index, wave_vector in enumerate(wave_vectors):
            eigenvalues[index] = pencil.faint_loss(wave_vector, eigenvalues[index], bands.vectors(index))
    return BlochBandSweep(
        wave_vectors=wave_vectors, omega=C0 * np.sqrt(eigenvalues),
        residuals=bands.residuals, exact=bands.exact, converged=bands.converged, warnings=warnings + share_warnings,
        hermitian=pencil.hermitian, tolerance=float(tolerance), basis_size=bands.basis_size,
        exact_seconds=full_solves.seconds, reduced_seconds=time.perf_counter() - started - full_solves.seconds,
        pml_shares=pml_shares, region_shares=region_shares, target_omega=pencil.omega,
        _fields=lambda index: pencil.fields(bands.vectors(index)))


def _count(value, name, smallest):
    if isinstance(value, bool) or int(value) != value or value < smallest:
        raise ValueError(f'Bloch band sweep: {name} must be an integer >= {smallest}, got {value!r}')
    return int(value)


def _replace_statics(pencil, wave_vectors, full_solves, bands, tolerance, max_exact, checkpoint):
    """bands (BlochBands) with a full solve at every reduced Bloch vector that lists a static gradient (3D, header; the
    limit of the full solver's own filter); beyond max_exact such a Bloch vector has converged False and a
    warning."""
    if pencil.dimensions == 2:
        return bands
    static = np.any(np.abs(bands.eigenvalues) <= STATIC_RELATIVE_K2 * pencil.target, axis=1) & ~bands.exact
    if not static.any():
        return bands
    eigenvalues, residuals, radii = bands.eigenvalues.copy(), bands.residuals.copy(), bands.radii.copy()
    exact, converged, skipped = bands.exact.copy(), bands.converged.copy(), bands.skipped.copy()
    warnings, solved, left = list(bands.warnings), {}, []
    mass = pencil.band_mass()[:, None]
    root_mass = np.sqrt(np.abs(mass))
    for index in map(int, np.flatnonzero(static)):
        if max_exact is not None and np.count_nonzero(exact) >= max_exact:
            converged[index] = False
            left.append(index)
            continue
        if checkpoint is not None:
            checkpoint()
        values, modes = full_solves(index)
        order = np.argsort(values[:full_solves.n_bands].real, kind='stable')   # the nearest ones come first
        values, modes = values[order], modes[:, order]
        if pencil.hermitian:
            values = values.real
        weighted = mass * modes
        remainder = pencil.apply(wave_vectors[index], modes) - weighted * values
        eigenvalues[index] = values
        residuals[index] = np.linalg.norm(remainder, axis=0) / (np.abs(values) * np.linalg.norm(weighted, axis=0))
        radii[index] = (np.linalg.norm(remainder / root_mass, axis=0) / np.linalg.norm(modes * root_mass, axis=0))
        exact[index], skipped[index] = True, 0
        converged[index] = residuals[index].max() <= tolerance
        solved[index] = modes
    if left:
        warnings.append(f"Bloch vector{'s' if len(left) > 1 else ''} {', '.join(map(str, left))}: a static field "
                        f'(omega = 0) stands in the place of a band after the limit of {max_exact} full solves')
    return BlochBands(eigenvalues, residuals, radii, exact, converged, skipped, bands.basis_size, warnings,
                      lambda index: solved[index] if index in solved else bands.vectors(index))


def _static_warnings(pencil, wave_vectors, eigenvalues):
    """[text] of the zone centres where omega = 0 lies nearer to the target than a reported band, yet its static fields
    were left out (3D)."""
    if pencil.dimensions == 2 or pencil.has_pml:
        return []
    farthest = np.max(np.abs(eigenvalues - pencil.target), axis=1)
    indices = [index for index in range(len(wave_vectors))
               if farthest[index] > pencil.target and pencil.is_zone_centre(wave_vectors[index])]
    if not indices:
        return []
    return [f"zone centre (Bloch vector {', '.join(map(str, indices))}): bands that end at omega = 0 there are left "
            'out (the eigen solve cannot tell them from the static fields); higher bands are listed in their place']


def _band_shares(pencil, bands, checkpoint):
    """(PML shares or None, region shares or None, [warning]) of every band, by the filter's measures; the warnings
    count the bands of reduced Bloch vectors that a full solve would have dropped."""
    in_region = pencil.search.get('in_region')
    if not pencil.has_pml and in_region is None:
        return None, None, []
    pml_shares = np.full(bands.eigenvalues.shape, np.nan)
    region_shares = np.full(bands.eigenvalues.shape, np.nan)
    for index in np.flatnonzero(np.isfinite(bands.eigenvalues).all(axis=1)):
        if checkpoint is not None:
            checkpoint()
        pml, region = pencil.shares(bands.vectors(index))
        pml_shares[index] = pml
        if region is not None:
            region_shares[index] = region
    warnings = []
    reduced = ~bands.exact[:, None]
    in_pml = int(np.count_nonzero(reduced & (pml_shares > PML_RESONANCE_FRACTION)))
    if in_pml:
        warnings.append(f'{in_pml} bands have more than {PML_RESONANCE_FRACTION:g} of their energy in the PML; a full '
                        'solve at their Bloch vector would drop them')
    if in_region is not None:
        smallest = pencil.search['min_region_fraction']
        outside = int(np.count_nonzero(reduced & (region_shares < smallest)))
        if outside:
            warnings.append(f'{outside} bands have less than {smallest:g} of their energy in the resonance region; a '
                            'full solve at their Bloch vector would drop them')
    return (pml_shares if pencil.has_pml else None), (None if in_region is None else region_shares), warnings


# ---- features bloch_bands and bloch_band_curves (definition_bloch_bands) ----
class BandDiagram:
    """Runtime of one bloch_bands feature: the path (corners (c, d) in units of 2 pi / meshed period of each axis,
    points_per_segment Bloch vectors on each straight part, its end included), the options of bloch_band_sweep (None:
    its defaults) and the sweep of the last eigenfrequency solve, without its modes."""

    def __init__(self, name, corners, points_per_segment, n_bands, tolerance=None, extra_modes=None,
                 max_full_solves=None):
        self.name = name
        self.corners = np.asarray(corners, dtype=np.float64)
        self.points_per_segment = _count(points_per_segment, 'points_per_segment', 1)
        if self.corners.ndim != 2 or self.corners.shape[0] == 0:
            raise ValueError(f"bloch_bands '{name}': the path needs corner points (n, d), got shape "
                             f'{self.corners.shape}')
        if np.any(np.all(self.corners[1:] == self.corners[:-1], axis=1)):
            raise ValueError(f"bloch_bands '{name}': two corners of the path that follow each other are equal")
        self.n_bands = int(n_bands)
        self.tolerance, self.extra_modes, self.max_full_solves = tolerance, extra_modes, max_full_solves
        self._solve = None   # the EigenSolve of the study run that the sweep belongs to
        self._sweep = None

    @property
    def n_segments(self) -> int:
        return len(self.corners) - 1

    @property
    def n_points(self) -> int:
        return 1 + self.n_segments * self.points_per_segment

    @property
    def guessed_solves(self) -> int:
        return full_solves_guess(self.n_points, self.n_segments, self.max_full_solves)

    def path(self):
        """(n_points, d) Bloch vectors in units of 2 pi / period; a corner is exactly the number given (a closed path
        ends on its first Bloch vector, which is then solved once)."""
        parts = [self.corners[:1]] + [np.linspace(start, stop, self.points_per_segment + 1, axis=0)[1:]
                                      for start, stop in zip(self.corners[:-1], self.corners[1:])]
        return np.concatenate(parts)

    def solve(self, solver, checkpoint=None):
        """Sweep the path; the result belongs to the present eigen solve of `solver`."""
        self._solve = self._sweep = None
        try:
            sweep = bloch_band_sweep(solver, self.path(), self.n_bands, per_period=True, tolerance=self.tolerance,
                                     extra_modes=self.extra_modes, max_exact=self.max_full_solves,
                                     checkpoint=checkpoint)
        except ValueError as exc:
            raise ValueError(f"bloch_bands '{self.name}': {exc}") from exc
        self._solve, self._sweep = solver.eigen_solve, sweep.without_vectors()

    def sweep(self, solver) -> BlochBandSweep:
        """The sweep of the solver's present eigen solve; ValueError when there is none."""
        if self._sweep is None or solver.eigen_solve is not self._solve:
            raise ValueError(f"bloch_bands '{self.name}': no bands of the current eigenfrequency solve (they are "
                             'solved by an eigenfrequency study only, after its resonances)')
        return self._sweep

    def summary(self) -> str:
        """Log text of the sweep."""
        sweep = self._sweep
        return (f"bloch_bands '{self.name}': {self.n_bands} bands at {self.n_points} Bloch vectors from "
                f'{sweep.n_exact} full solves ({sweep.exact_seconds:.3g} s; the others {sweep.reduced_seconds:.3g} s), '
                f'worst relative residual {np.max(sweep.residuals):.2g} (tolerance {sweep.tolerance:g})')

    def path_lengths(self, solver):
        """(n_points,) length of the path up to each Bloch vector [rad/m]."""
        steps = np.linalg.norm(np.diff(self.sweep(solver).wave_vectors, axis=0), axis=1)
        return np.concatenate([[0.0], np.cumsum(steps)])

    def corner_points(self) -> list:
        """Numbers of the Bloch vectors (from 0) at the corners."""
        return [segment * self.points_per_segment for segment in range(self.n_segments + 1)]

    def table(self, solver) -> dict:
        """'table' result: one row per Bloch vector and band (definition_bloch_bands lists the columns)."""
        sweep = self.sweep(solver)
        n_points, n_bands = sweep.omega.shape
        axes = 'xyz'[:sweep.wave_vectors.shape[1]]
        omega = sweep.omega.ravel()
        moving = omega.real > STATIC_OMEGA * sweep.target_omega   # False for a band not found (nan) too
        wavelength = np.full(omega.size, np.nan)
        wavelength[moving] = 2.0 * math.pi * C0 / omega.real[moving]
        quality = [q_factor_of(value) if moves else math.nan for value, moves in zip(omega, moving)]
        pml = np.zeros(omega.size) if sweep.pml_shares is None else sweep.pml_shares.ravel()

        def per_point(values):
            return np.repeat(values, n_bands).tolist()
        columns = [('point', '1', per_point(np.arange(n_points))),
                   ('path_length', 'rad/m', per_point(self.path_lengths(solver)))]
        columns += [(f'k{axis}', 'rad/m', per_point(sweep.wave_vectors[:, index])) for index, axis in enumerate(axes)]
        columns += [('band', '1', np.tile(np.arange(1, n_bands + 1), n_points).tolist()),
                    ('frequency', 'Hz', (omega.real / (2.0 * math.pi)).tolist()),
                    ('frequency_imag', 'Hz', (omega.imag / (2.0 * math.pi)).tolist()),
                    ('wavelength', 'm', wavelength.tolist()), ('q_factor', '1', quality),
                    ('pml_fraction', '1', pml.tolist()), ('residual', '1', sweep.residuals.ravel().tolist()),
                    ('full_solve', '1', per_point(sweep.exact.astype(np.int64)))]
        if sweep.region_shares is not None:
            columns.append((*REGION_COLUMN, sweep.region_shares.ravel().tolist()))
        return {'kind': 'table', 'columns': [name for name, _, _ in columns], 'units': [unit for _, unit, _ in columns],
                'rows': [list(row) for row in zip(*(values for _, _, values in columns))], **self._extras(sweep)}

    def curves(self, solver) -> dict:
        """'xy' result: the frequency of every band against the path length."""
        sweep = self.sweep(solver)
        lengths = self.path_lengths(solver)
        names = [f'band_{number}' for number in range(1, self.n_bands + 1)]
        return {'kind': 'xy', 'x': lengths, 'x_label': 'Path length of the Bloch vector', 'x_unit': 'rad/m',
                'y_label': 'Frequency',
                'series': {name: sweep.omega.real[:, index] / (2.0 * math.pi) for index, name in enumerate(names)},
                'series_units': {name: 'Hz' for name in names},
                'corner_lengths': lengths[self.corner_points()].tolist(), **self._extras(sweep)}

    def _extras(self, sweep) -> dict:
        return {'n_points': self.n_points, 'n_full_solves': sweep.n_exact,
                'n_unconverged': int(np.count_nonzero(~sweep.converged)), 'full_solve_seconds': sweep.exact_seconds,
                'reduced_seconds': sweep.reduced_seconds, 'basis_size': int(sweep.basis_size),
                'tolerance': sweep.tolerance, 'corner_points': self.corner_points(),
                'target_wavelength': 2.0 * math.pi * C0 / sweep.target_omega, 'warnings': list(sweep.warnings)}


class BandCurves:
    """Runtime of one bloch_band_curves feature: the bloch_bands feature it draws (by name; '' = the only one)."""

    def __init__(self, name, source=''):
        self.name, self.source = name, str(source or '')

    def curves(self, solver) -> dict:
        diagrams = [diagram for diagram in solver.dispersion_sweeps if self.source in ('', diagram.name)]
        if len(diagrams) != 1:
            wanted = f" named '{self.source}'" if self.source else ''
            raise ValueError(f"bloch_band_curves '{self.name}': the physics has {len(diagrams)} enabled bloch_bands "
                             f'features{wanted}, needs one')
        return diagrams[0].curves(solver)


def solve_band_diagrams(solver, progress=None) -> list:
    """solver_hooks.DispersionSweepSolver.solve_dispersion_sweeps of the em_fdfd types: the sweep of every BandDiagram
    in solver.dispersion_sweeps -> [(log level, text)]. The resonances, the fields and the system stay as they are."""
    lines, solved = [], 0
    diagrams = list(solver.dispersion_sweeps)
    for index, diagram in enumerate(diagrams):
        later = sum(other.guessed_solves for other in diagrams[index + 1:])

        def checkpoint(count, solved=solved, later=later, guess=diagram.guessed_solves):
            # one more than done while it runs, so that done / total grows with every solve and stays below 1
            progress(solved + count, solved + max(guess, count + 1) + later)
        diagram.solve(solver, None if progress is None else checkpoint)
        sweep = diagram.sweep(solver)
        solved += sweep.n_exact
        if progress is not None:
            progress(solved, solved + later)
        lines.append(('info', diagram.summary()))
        lines += [('warning', f"bloch_bands '{diagram.name}': {text}") for text in sweep.warnings]
    return lines
