"""Residual-checked reduced basis of a parameter sweep of sparse systems A(p) x = b(p) (the FDFD wavelength sweeps of a
frequency_domain study, sweep_method 'reduced'): each point first tries the minimal-residual solution in the span of
earlier exact solutions and accepts it only below a relative residual tolerance; otherwise the caller solves exactly
and adds that solution to the basis. Run-backend arrays (numpy / scipy CSR or cupy / cupyx CSR), complex128."""
# Per tried point: W = A V (k sparse products), W = Q R (thin QR, O(n k^2)), y = R^-1 Q^H b, x = V y and the true
# residual ||b - W y|| / ||b|| (one host sync): no affine split of A(p) is needed, so every operator term (stretched PML
# rows, dispersive poles, conducting sheets, conformal fractions) is reproduced exactly; the price is one assembly per
# point, which the sweep pays anyway. The accepted solution has a relative residual <= tolerance (its error is bounded
# by cond(A) times that, near a resonance of quality Q about Q times). Basis: Gram-Schmidt twice against the kept
# columns, a solution keeping less than DEFLATION_TOLERANCE of its norm adds nothing; a full basis restarts from the new
# solution (a sequential sweep then tracks the local band). The QR runs on the kept columns only, so a rank-deficient W
# (a basis vector with A v ~ 0, impossible for a non-singular A) would surface as an inaccurate solve or an exactly
# singular R (`_least_squares` None), a rejected try either way, never accepted.
# Several right-hand sides per point (the em3d tetrahedral driven solve: volume sources + every port excitation):
# try_reduced_block shares A V and the QR among the columns and accepts the point only when every column meets the
# tolerance (else one exact factorisation solves them all anyway); add_block keeps one point's columns together (a
# restart happens before the block, never inside it). This is a least-squares Petrov-Galerkin projection (test space
# A V), not Galerkin V^H A V: its residual is minimal and checked exactly, with no estimate.
import math

import numpy as np

DEFLATION_TOLERANCE = 1e-10
SWEEP_METHODS = ('direct', 'reduced')


class ResidualReducedBasis:
    """Basis of up to max_basis exact solutions (n unknowns, complex128 columns of the run backend) and the sweep
    record (exact / reduced solves, worst accepted residual, restarts)."""

    def __init__(self, n_unknowns, xp, tolerance=1e-7, max_basis=20, label='reduced sweep'):
        tolerance, max_basis = float(tolerance), int(max_basis)
        if not (math.isfinite(tolerance) and 0.0 < tolerance < 1.0):
            raise ValueError(f'{label}: tolerance must be in (0, 1), got {tolerance!r}')
        if max_basis < 2:
            raise ValueError(f'{label}: max_basis must be >= 2, got {max_basis!r}')
        self.n_unknowns = int(n_unknowns)
        self.tolerance = tolerance
        self.max_basis = max_basis
        self.label = label
        self._xp = xp
        self.columns = xp.zeros((self.n_unknowns, max_basis), dtype=np.complex128)
        self.size = 0
        self.n_exact = 0            # points solved exactly (each added to the basis)
        self.n_reduced = 0          # points accepted from the basis
        self.n_rejected = 0         # reduced tries above the tolerance (then solved exactly)
        self.n_restarts = 0         # full bases restarted
        self.n_deflated = 0         # exact solutions that added no direction
        self.worst_accepted = 0.0   # largest relative residual of an accepted reduced solution
        self.last_residual = math.nan   # relative residual of the last reduced try (nan: none)

    def try_reduced(self, operator, rhs):
        """x (flat, complex128) of the minimal residual over the basis when its relative residual is <= tolerance,
        else None (the caller solves exactly and calls add); a zero rhs gives x = 0."""
        xp = self._xp
        rhs = xp.asarray(rhs, dtype=np.complex128).ravel()
        if rhs.shape != (self.n_unknowns,):
            raise ValueError(f'{self.label}: rhs of {rhs.shape} values, the basis has {self.n_unknowns} unknowns')
        rhs_norm = float(xp.linalg.norm(rhs))
        if rhs_norm == 0.0:
            self.n_reduced += 1
            self.last_residual = 0.0
            return xp.zeros(self.n_unknowns, dtype=np.complex128)
        if self.size == 0:
            self.last_residual = math.nan
            return None
        basis = self.columns[:, :self.size]
        images = operator @ basis   # (n, k) dense
        images = xp.asarray(images, dtype=np.complex128)
        coordinates = self._least_squares(images, rhs)
        if coordinates is None:
            self.last_residual = math.nan
            self.n_rejected += 1
            return None
        residual = float(xp.linalg.norm(rhs - images @ coordinates)) / rhs_norm
        self.last_residual = residual
        if not (math.isfinite(residual) and residual <= self.tolerance):
            self.n_rejected += 1
            return None
        self.n_reduced += 1
        self.worst_accepted = max(self.worst_accepted, residual)
        return basis @ coordinates

    def try_reduced_block(self, operator, rhs_block):
        """(n, k) minimal-residual solutions of operator X = B over the basis (one A V and one QR shared by the k
        columns) when every column's relative residual is <= tolerance (zero columns give 0), else None (the caller
        solves the block exactly and calls add_block); one point of the sweep record either way."""
        xp = self._xp
        rhs = xp.asarray(rhs_block, dtype=np.complex128)
        if rhs.ndim != 2 or rhs.shape[0] != self.n_unknowns:
            raise ValueError(f'{self.label}: rhs block of shape {rhs.shape}, the basis has {self.n_unknowns} unknowns')
        rhs_norms = xp.linalg.norm(rhs, axis=0)
        if rhs.shape[1] == 0 or float(rhs_norms.max()) == 0.0:   # all-zero block: X = 0, no factorisation
            self.n_reduced += 1
            self.last_residual = 0.0
            return xp.zeros(rhs.shape, dtype=np.complex128)
        if self.size == 0:
            self.last_residual = math.nan
            return None
        basis = self.columns[:, :self.size]
        images = xp.asarray(operator @ basis, dtype=np.complex128)   # (n, size) dense
        coordinates = self._least_squares(images, rhs)              # (size, k)
        if coordinates is None:
            self.last_residual = math.nan
            self.n_rejected += 1
            return None
        residual_norms = xp.linalg.norm(rhs - images @ coordinates, axis=0)
        relative = xp.where(rhs_norms > 0.0, residual_norms / xp.where(rhs_norms > 0.0, rhs_norms, 1.0), 0.0)
        residual = float(relative.max()) if relative.size else 0.0   # one host sync per point
        self.last_residual = residual
        if not (math.isfinite(residual) and residual <= self.tolerance):
            self.n_rejected += 1
            return None
        self.n_reduced += 1
        self.worst_accepted = max(self.worst_accepted, residual)
        return basis @ coordinates

    def _least_squares(self, images, rhs):
        """Coordinates R^-1 Q^H rhs of the thin QR of W = images, None when R is exactly singular (numpy raises; cupy
        returns non-finite values, which the residual test rejects)."""
        xp = self._xp
        q, r = xp.linalg.qr(images)
        try:
            return xp.linalg.solve(r, q.conj().T @ rhs)
        except np.linalg.LinAlgError:
            return None

    def add_block(self, solutions) -> int:
        """Add the k exact solution columns (n, k) of one point (one exact solve in the record); a basis without room
        for all k restarts from them, so one point's columns stay together. ValueError when k exceeds max_basis.
        Returns the directions added."""
        xp = self._xp
        block = xp.asarray(solutions, dtype=np.complex128)
        if block.ndim != 2 or block.shape[0] != self.n_unknowns:
            raise ValueError(f'{self.label}: solution block of shape {block.shape}, the basis has {self.n_unknowns}')
        count = block.shape[1]
        if count > self.max_basis:
            raise ValueError(f'{self.label}: {count} right-hand sides per point exceed rom_max_basis {self.max_basis}: '
                             'raise rom_max_basis to a multiple of the excitations')
        self.n_exact += 1
        if self.size + count > self.max_basis:
            self.size = 0
            self.n_restarts += 1
        added = 0
        for column in range(count):
            added += self._append(block[:, column])
        return added

    def _append(self, solution) -> bool:
        """Orthonormalise one solution against the kept columns and keep it (False: no new direction)."""
        xp = self._xp
        vector = xp.array(solution, dtype=np.complex128).ravel()
        norm = float(xp.linalg.norm(vector))
        if norm == 0.0:
            self.n_deflated += 1
            return False
        basis = self.columns[:, :self.size]
        for _ in range(2):   # classical Gram-Schmidt twice
            if self.size:
                vector -= basis @ (basis.conj().T @ vector)
        kept = float(xp.linalg.norm(vector))
        if kept <= DEFLATION_TOLERANCE * norm:
            self.n_deflated += 1
            return False
        self.columns[:, self.size] = vector / kept
        self.size += 1
        return True

    def add(self, solution) -> bool:
        """Add an exact solution (flat) to the basis (a full basis restarts from it); False when it added no
        direction."""
        xp = self._xp
        vector = xp.array(solution, dtype=np.complex128).ravel()
        if vector.shape != (self.n_unknowns,):
            raise ValueError(f'{self.label}: solution of {vector.shape} values, the basis has {self.n_unknowns}')
        self.n_exact += 1
        if self.size == self.max_basis:
            self.size = 0
            self.n_restarts += 1
        norm = float(xp.linalg.norm(vector))
        if norm == 0.0:
            self.n_deflated += 1
            return False
        basis = self.columns[:, :self.size]
        for _ in range(2):   # classical Gram-Schmidt twice
            if self.size:
                vector -= basis @ (basis.conj().T @ vector)
        kept = float(xp.linalg.norm(vector))
        if kept <= DEFLATION_TOLERANCE * norm:
            self.n_deflated += 1
            return False
        self.columns[:, self.size] = vector / kept
        self.size += 1
        return True

    def record(self) -> dict:
        """JSON-able sweep record (summary frequency_domain wavelength_sweep)."""
        tried = self.n_reduced + self.n_rejected
        return {'method': 'reduced', 'tolerance': self.tolerance, 'max_basis': self.max_basis,
                'exact_solves': self.n_exact, 'reduced_solves': self.n_reduced, 'rejected_tries': self.n_rejected,
                'restarts': self.n_restarts, 'deflated': self.n_deflated, 'basis_size': self.size,
                'worst_accepted_residual': self.worst_accepted,
                'acceptance': (self.n_reduced / tried) if tried else math.nan}

    def release(self):
        """Drop the basis columns (the sweep ended)."""
        self.columns = None
        self.size = 0


def reduced_basis_bytes(n_unknowns, max_basis) -> dict:
    """{'basis': kept columns, 'solve': the per-point temporaries (A V, Q, R and vectors)} [bytes] (memory
    estimates)."""
    column = 16 * int(n_unknowns)
    return {'basis': column * int(max_basis), 'solve': column * (2 * int(max_basis) + 3)}
