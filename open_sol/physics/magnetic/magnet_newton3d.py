"""Newton solve of magnetostatics_3d on tetrahedra with nonlinear magnets (magnet_law.py), saturating materials beside
them included: the reduced scalar potential u minimises a convex co-energy; host numpy, the linear solves on the
FEMDiffusionSystem3D of MagneticFEMPhysics3D. NonlinearMagnets3D is the loop, MagnetRegion / CurveRegion the laws at
the rule points."""
# mu0 H = mu0 T - grad u, B = mu0 H + J(H) in the nonlinear elements (the linear ones: mu (mu0 T - grad u) + B_r). With
# K0 = the operator of mu_r = 1 in the nonlinear elements (mu_dc elsewhere, thin sheets) and f0 its drive load,
#     G(u) = u . K0 u / 2 - f0 . u + mu0 int int_0^H J . dH dV    (convex: dB / dH is symmetric positive definite),
#     r = K0 u - f0 - int grad v . J dV,    tangent K0 + E,    E = int grad v . (dJ / dH) / mu0 . grad w dV.
# E is one entry of system.extra_terms, so the base stiffness is kept over the steps and only nonlinear elements are
# re-assembled; the tangent stays symmetric positive definite (every solver of the linear problem holds). The magnet law
# acts per rule point; a saturating curve per element at |H|_rms (the discrete problem of the Anderson / Picard loop,
# saturation.run_saturation_loop: same solution), whose tangent has the rank-one part (mu_d - mu) g g^T / (H_rms^2 V), g
# = int grad v . H. The linear solves return corrections: their residual error does not limit the converged one.
import numpy as np

from ...core.backend import array_module, to_host
from ...core.constants import MU0
from ...fem.assembly3d import (_tensor_blocks, assemble_lagrange_gradient_load_3d, blocks_csr, element_chunks_3d,
                               rule_values_3d)
from ...fem.elements3d import lagrange_basis_3d, piola_vectors_3d
from ...fem.quadrature3d import tetrahedron_rule
from .system_fem import ARMIJO_FRACTION, ENERGY_ROUNDING

TANGENT_TERM = 'nonlinear magnet tangent'   # key of E in system.extra_terms while a solve runs
MIN_STEP = 2.0 ** -10   # smallest line-search step: past a knee the tangent is up to ~20 (magnet) or 1e4 (iron) softer


class _Region:
    """Nonlinear elements (sorted int64) with their coil field T (m, q, 3) [A/m] (None without a coil); the loop sets
    weights (m, q); evaluate with tangent keeps field = H, polarization = J (m, q, 3) and coenergy (the region's
    integral of int J . dH [J])."""

    def __init__(self, elements, coil_field=None):
        self.elements = elements
        self.coil_field = coil_field
        self.weights = self.field = self.polarization = None
        self.coenergy = 0.0


class MagnetRegion(_Region):
    """The elements of a magnet_law.MagnetLaw in its row order; along (m, q): H along the easy axis."""

    def __init__(self, elements, law, coil_field=None):
        super().__init__(elements, coil_field)
        self.law = law
        self.rows = np.arange(law.size)
        self.along = None
        self._stiffness = None

    def evaluate(self, field, tangent) -> float:
        """The co-energy integral at H = field; tangent True: also J, dJ / dH and H_par (kept)."""
        polarization, stiffness, coenergy, along = self.law.field_terms(self.rows, field, tangent=tangent)
        total = float(np.einsum('mq,mq->', coenergy, self.weights))
        if tangent:
            self.field, self.polarization, self.coenergy, self.along = field, polarization, total, along
            self._stiffness = stiffness
        return total

    def linear_flux(self, vectors) -> np.ndarray:
        """dJ / dH . vectors (m, q, 3) at the kept evaluation."""
        return np.einsum('mqab,mqb->mqa', self._stiffness, vectors)

    def tangent_blocks(self, part, gradients) -> np.ndarray:
        """(m, n, n) blocks of E on the elements of slice `part` (physical gradients (m, q, n, 3))."""
        return _tensor_blocks(gradients, gradients, self._stiffness[part] / MU0, self.weights[part])


class CurveRegion(_Region):
    """Saturating elements with an isotropic curve per element at |H|_rms: curve_terms(|H| (m,)) -> (secant mu,
    differential mu_d [H/m], co-energy int_0^H B dH [J/m^3]); strength (m,): the kept |H|_rms."""

    def __init__(self, elements, curve_terms, coil_field=None):
        super().__init__(elements, coil_field)
        self.curve_terms = curve_terms
        self.strength = None
        self._excess = self._rank_one = None

    def evaluate(self, field, tangent) -> float:
        volume = self.weights.sum(axis=1)
        square = np.einsum('mqc,mqc,mq->m', field, field, self.weights) / volume
        strength = np.sqrt(square)
        secant, differential, coenergy = self.curve_terms(strength)
        total = float((coenergy - 0.5 * MU0 * square) @ volume)
        if tangent:
            self._excess = secant - MU0
            positive = square > 0.0
            self._rank_one = np.where(positive, (differential - secant) / np.where(positive, square * volume, 1.0), 0.0)
            self.field, self.coenergy, self.strength = field, total, strength
            self.polarization = self._excess[:, None, None] * field
        return total

    def linear_flux(self, vectors) -> np.ndarray:
        """dJ / dH . vectors at H = 0 (the start solve: no rank-one part there)."""
        return self._excess[:, None, None] * vectors

    def tangent_blocks(self, part, gradients) -> np.ndarray:
        weights = self.weights[part]
        stiffness = np.einsum('mqic,mqjc,mq->mij', gradients, gradients, weights, optimize=True)
        load = np.einsum('mqic,mqc,mq->mi', gradients, self.field[part], weights)
        return (self._excess[part][:, None, None] * stiffness
                + self._rank_one[part][:, None, None] * load[:, :, None] * load[:, None, :]) / MU0


class NonlinearMagnets3D:
    """Exact-tangent Newton with an Armijo line search on the co-energy change; stops when max |s d| <= tol max |u| and
    max |r_free| <= tol x max(|load|, |internal force|) (the 2D criteria, system_fem). Counters over every run;
    last_warning: the text of an unconverged run, else None."""

    def __init__(self, tolerance, max_iterations, rule_degree, chunk, label):
        self.tolerance = float(tolerance)
        self.max_iterations = int(max_iterations)
        self.rule_degree = int(rule_degree)
        self.chunk = int(chunk)
        self.label = label
        self.n_runs = self.total_iterations = self.n_unconverged = self.total_backtracks = 0
        self.last_warning = None
        self.last_residuals = []   # relative residual at the start and after every step of the last run

    def solve(self, system, regions, assemble, drive, started) -> bool:
        """Solve for system.values (in place; a start value when `started`, else the solution linearised at H = 0
        comes first). assemble(): system.assemble of the base coefficients (mu_r = 1 in the regions' elements); drive()
        -> f0 or None, asked after the first assembly. The regions keep the evaluation at the solution. False:
        unconverged (last_warning)."""
        self.n_runs += 1
        self.last_warning = None
        for region in regions:
            _, _, region.weights = rule_values_3d(system.full, system.values, region.elements, self.rule_degree)
        try:
            return self._solve(system, regions, assemble, drive, started)
        finally:
            system.extra_terms.pop(TANGENT_TERM, None)

    def _solve(self, system, regions, assemble, drive, started) -> bool:
        base_load = None
        if not started:   # the linear problem of J(0) + dJ / dH(0) H
            for region in regions:
                region.evaluate(np.zeros(region.weights.shape + (3,)), True)
            tangent = self._assemble_tangent(system, regions, assemble)
            base_load = self._base_load(system, drive)
            load = base_load.copy()
            for region in regions:
                vector = region.polarization
                if region.coil_field is not None:
                    vector = vector + region.linear_flux(region.coil_field)
                load += self._gradient_load(system, region, vector)
            free = system.free_ids()
            step = self._correction(system, system._matrix @ system.values - load)
            system.set_free_values(system.values[free] + step)
        self._evaluate_at(system, regions, system.values)
        start_values = system.values.copy()
        tangent = self._assemble_tangent(system, regions, assemble)   # writes the present fixed values
        if base_load is None:
            base_load = self._base_load(system, drive)
        if not np.array_equal(start_values, system.values):   # a moved constraint: the old tangent stays a descent
            self._evaluate_at(system, regions, system.values)   # metric (positive definite)
        internal = system._matrix @ system.values - tangent @ system.values   # K0 u
        residual, load, relative = self._residual(system, regions, internal, base_load)
        self.last_residuals = [relative]
        iterations, converged = 0, False
        while iterations < self.max_iterations:
            free = system.free_ids()
            if iterations:   # the first step's tangent is assembled above
                tangent = self._assemble_tangent(system, regions, assemble)
                internal = system._matrix @ system.values - tangent @ system.values
            direction = np.zeros(system.values.size)
            direction[free] = self._correction(system, residual)
            slope = float(residual[free] @ direction[free])   # < 0 for the positive definite tangent
            if not slope < 0.0:
                converged = self.last_residuals[-1] <= self.tolerance   # already at the minimum
                if not converged:
                    self.last_warning = (f'{self.label()}: Newton step {iterations + 1} is no descent direction (r . '
                                         f'd = {slope:.3g}); stopped')
                break
            step, change = self._line_search(system, regions, tangent, direction, internal - base_load, slope)
            if step is None:
                self.last_warning = (f'{self.label()}: the line search of Newton step {iterations + 1} found no '
                                     f'energy decrease down to step {MIN_STEP:g}; stopped')
                break
            system.set_free_values(system.values[free] + step * direction[free])
            internal += step * change
            iterations += 1
            residual, load, relative = self._residual(system, regions, internal, base_load)
            self.last_residuals.append(relative)
            if (step * float(np.abs(direction).max(initial=0.0))
                    <= self.tolerance * float(np.abs(system.values).max(initial=0.0)) and relative <= self.tolerance):
                converged = True
                break
        else:
            self.last_warning = (f'{self.label()}: Newton (nonlinear magnets) did not converge in '
                                 f'{self.max_iterations} steps (relative residual {self.last_residuals[-1]:.3g}); the '
                                 'fields are those of the last step')
        system._load = load + tangent @ system.values   # reactions of the last operator: A u - load = the residual
        self.total_iterations += iterations
        self.n_unconverged += int(not converged)
        return converged

    def _line_search(self, system, regions, tangent, direction, linear_force, slope) -> tuple:
        """(step s, K0 d) with G(u + s d) - G(u) <= ARMIJO_FRACTION s slope (+ round-off slack), s halved down to
        MIN_STEP, and the regions evaluated with tangents at u + s d; (None, None) without a decrease. linear_force =
        K0 u - f0. The change is summed from its parts, never as a difference of totals."""
        operated = system._matrix @ direction - tangent @ direction   # K0 d
        linear, curvature = float(direction @ linear_force), float(direction @ operated)
        origins = [region.field for region in regions]
        changes = [self._potential_field(system, region, direction) for region in regions]
        before = MU0 * sum(region.coenergy for region in regions)
        step = 1.0
        while True:
            after = MU0 * sum(region.evaluate(origin + step * change, False)
                              for region, origin, change in zip(regions, origins, changes))
            change_of_energy = step * linear + 0.5 * step * step * curvature + (after - before)
            slack = ENERGY_ROUNDING * (abs(before) + abs(after) + abs(step * linear) + abs(slope))
            if change_of_energy <= ARMIJO_FRACTION * step * slope + slack:
                break
            if step <= MIN_STEP:
                if change_of_energy > slack:
                    return None, None
                break
            step *= 0.5
            self.total_backtracks += 1
        for region, origin, change in zip(regions, origins, changes):
            region.evaluate(origin + step * change, True)
        return step, operated

    def _residual(self, system, regions, internal, base_load) -> tuple:
        """(r (n_dofs,), load f0 + int grad v . J, max |r_free| over max(|load|, |internal|)); with periodic ties the
        reduced rows count."""
        load = base_load.copy()
        for region in regions:
            load += self._gradient_load(system, region, region.polarization)
        residual = internal - load
        reduced = residual[system.free_ids()]
        if system.reduction is not None:
            reduced = system.reduction.restrict(reduced)
        scale = max(float(np.abs(load).max(initial=0.0)), float(np.abs(internal).max(initial=0.0)), 1e-300)
        return residual, load, float(np.abs(reduced).max(initial=0.0)) / scale

    def _assemble_tangent(self, system, regions, assemble):
        """E at the regions' kept evaluations, joined to the operator and factorised."""
        system.extra_terms[TANGENT_TERM] = tangent = self._tangent_matrix(system, regions)
        assemble()
        return tangent

    def _tangent_matrix(self, system, regions):
        full = system.full
        _, reference_gradients = lagrange_basis_3d(full.order, tetrahedron_rule(self.rule_degree).points)
        n_local = full.n_local
        blocks = np.empty((sum(region.elements.size for region in regions), n_local, n_local))
        offset = 0
        for region in regions:
            start = 0
            for chunk, geometry in element_chunks_3d(full.mesh, region.elements):
                part = slice(start, start + len(chunk))
                blocks[offset + part.start:offset + part.stop] = region.tangent_blocks(
                    part, piola_vectors_3d(reference_gradients, geometry))
                start = part.stop
            offset += region.elements.size
        return blocks_csr(full, np.concatenate([region.elements for region in regions]), blocks)

    def _correction(self, system, residual) -> np.ndarray:
        """Free-dof solution d of (tangent) d = -residual on the assembled operator."""
        rhs = -residual[system.free_ids()]
        if not rhs.size:
            return rhs
        if system.reduction is not None:
            rhs = system.reduction.restrict(rhs)
        xp, dtype = array_module(system.backend), system._solve_dtype()
        solution = xp.zeros(rhs.size, dtype=dtype)
        system.linear_solver.solve(xp.asarray(rhs, dtype=dtype), solution, 'rhs')
        system.n_solves += 1
        solution = np.asarray(to_host(solution), dtype=np.float64)
        return solution if system.reduction is None else system.reduction.prolong(solution)

    def _potential_field(self, system, region, values) -> np.ndarray:
        """-grad u / mu0 (m, q, 3) [A/m] of dof values at the region's rule points."""
        field = np.empty(region.weights.shape + (3,))
        for start in range(0, region.elements.size, self.chunk):
            part = slice(start, start + self.chunk)
            field[part] = rule_values_3d(system.full, values, region.elements[part], self.rule_degree)[1]
        field /= -MU0
        return field

    def _evaluate_at(self, system, regions, values) -> None:
        for region in regions:
            field = self._potential_field(system, region, values)
            if region.coil_field is not None:
                field += region.coil_field
            region.evaluate(field, True)

    def _gradient_load(self, system, region, vector) -> np.ndarray:
        return assemble_lagrange_gradient_load_3d(system.full, vector, elements=region.elements,
                                                  degree=self.rule_degree)

    @staticmethod
    def _base_load(system, drive) -> np.ndarray:
        load = drive()
        return np.zeros(system.full.n_dofs) if load is None else load
