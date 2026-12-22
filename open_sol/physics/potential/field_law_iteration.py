"""The iteration that solves field laws J = c(|E|) E (field_law.FieldLaws) inside a Lagrange potential solver:
FieldLawIteration, a base class over one linear solve per iteration (`_solve_linear`). Subclasses: field_law_newton.
FieldLawNewton (static solvers), field_law_transient (one implicit time step), field_law_ac.ACFieldLaws (phasors: the
real and imaginary part as one real unknown: 2 n local dofs, K standing for diag(K, K)). Also what they share: the dofs
of the law elements (LawDofs), the unit element stiffness (unit_blocks) and the constants.

Discretisation. One c per element, at the element's root mean square field e = |E|_rms, e^2 = u^T K u / |K| (u the local
V dofs, K the unit stiffness int grad phi_i . grad phi_j, |K| the element measure, x r axisymmetric): the exact |E| on
linear elements. The operator, J = c E, q_joule and the material arrays all use this c. It makes the element energy
|K| int_0^e c(s) s ds, whose gradient is c K u; for a monotone law (c e rising with e) it is convex, so the discrete
problem has one solution (whatever symmetric positive linear operator the laws are added to: other materials, the
capacities of a time step, contact layers).

Iteration (flux and field as two unknowns, the flux eliminated per element). At a point u_k of an element, with
g = K u_k, e_k, c_k = c(e_k) and m_k = dln c / dln e, the linearised flux of a new u is
    f(u) = c_k K u + tau_k g (g . u) - m_k c_k g,        tau_k = m_k c_k / (|K| e_k^2):
c_k K + tau_k g g^T joins the operator, + m_k c_k g the load, one linear solve gives u. Its flux along the field,
w = c_k (e^2 + m_k (s^2 / e_k^2 - s)) / e with s = g . u / |K|, lies on the tangent; the next point is theta u with
    theta = min(1, c^-1(w) / e)      (c^-1: the field that carries the flux w by the law itself),
the smaller of the two points of the law, at the new field and at the new flux.
Why this works for J ~ E^n, n = 1 .. 50 (a nonlinear layer on a load line, flux falling with its field): for a rising
convex law the tangent lies below it, so the new field is too large and the new flux too small, and the flux point lies
between the old point and the solution; for a concave one (n < 1) the tangent lies above and the field point does. So
the points rise monotonically towards the solution from any start below it, one linear solve each, and a start above
falls below it in one step. Plain Newton (theta = 1) would shrink an overestimated field by 1 - 1/n per iteration only.
In two and three dimensions this is no proof: neighbours can overshoot in turn (their flux then points against the
field). A solve that stalls that way or does not finish in COLD_ITERATIONS continues from its best state as plain Newton
with an exact line search on the convex energy, which converges from anywhere, but shrinks the field of regions that
carry next to nothing by 1 / n per step only: after a stall the iteration above therefore takes over again near the
solution, from a linear solve that smooths the field of those regions (_smoothed_coefficient).

Start: the last solution (WARM_ITERATIONS), else one linear solve with c = START_FRACTION x the smallest coefficient of
the other materials in every law element: the laws then take nearly all the voltage and their first flux is too small.
Without any voltage difference among the held dofs (current drives only, `_current_driven`) that flux is the drive's
whatever c and the field is what the start got wrong, so the first point is the flux point, above the field too.

Convergence: sum |c(e) K u - f(u)| <= tolerance sum |f(u)| over the law elements (the flux the balance used against the
flux of the law at the solved field) and the change of the element fields <= tolerance x the largest one. A c many
decades off fails the first test however little V still moves."""
import math

import numpy as np

from ...core.iteration_log import IterationStream
from ...fem.assembly import _tensor_blocks
from ...fem.elements import curved_elements, element_geometry, lagrange_basis, physical_gradients
from ...fem.elements3d import lagrange_basis_3d, piola_vectors_3d, tetrahedron_geometry
from ...fem.quadrature import CURVED_DEGREE, triangle_rule
from ...fem.quadrature3d import tetrahedron_rule

WARM_ITERATIONS = 10
COLD_ITERATIONS = 60
LINE_SEARCH_ITERATIONS = 100
STALLED_ITERATIONS = 8           # successive cold iterations with reversed flux that call the line search early
STALLED_FRACTION = 0.1           # flux share of reversed elements that counts as such
SMOOTHED_FRACTION = 1e-6         # x c where the largest flux is: smallest c of the smoothing solve
HANDOVER_ERROR = 1e-2            # flux error at which the line search hands back to the iteration above
START_FRACTION = 1e-6            # x the smallest linear coefficient: c of the cold start
FLOOR_FRACTION = 1e-30           # x the largest linear coefficient: smallest c of a law (0 at E = 0 is singular)
FIELD_FLOOR = 1e-9               # x the largest law field: |E| the laws are linearised at where the field is ~0
MINIMUM_SLOPE = -0.9             # m is not taken lower while iterating (the tangent stays positive definite)
REVERSED_FRACTION = 0.01         # flux share of reversed elements that sends a warm start back to the cold one
_CHUNK_ELEMENTS = 4096


class LawDofs:
    """The dofs of the law elements in the assembly numbering (kept: fem.assembly keeps the pattern per object)."""

    def __init__(self, element_dofs, n_dofs):
        self.element_dofs = element_dofs
        self.n_dofs = n_dofs
        self.rows = np.arange(len(element_dofs))


class NonFiniteSolution(RuntimeError):
    """A linear solve gave non-finite potentials."""


class SolveLimitReached(Exception):
    """The iteration used up its linear solves (`solves_left`)."""


class FieldLawIteration:
    """The iteration of the module docstring for `laws` (field_law.FieldLaws) with the unit stiffness `_blocks`
    (m, n, n) and measures `_measure` (m,) of its elements; `_iterate()` -> (last step, converged). A subclass gives
    `_solve_linear` (one linear solve), `_solution`, `_local`, `_linear_quadratic`, `_label`, `_stream_label` and
    `_tolerance`, may override the other hooks, and sets `warm` when `_solution()` is a state to start from."""

    _flux_scale = 1.0                      # the assembled operator holds _flux_scale x c
    _reversed_limit = REVERSED_FRACTION    # share of reversed flux that ends a warm start
    _reference_field = 0.0                 # field changes are measured against at least this [V/m]
    _reference_flux = 0.0                  # flux errors are measured against at least this sum of |flux|
    solves_left = math.inf                 # linear solves the iteration may still take (SolveLimitReached)

    def __init__(self):
        self.laws = None
        self.warm = False             # _solution() is a solution (or a seed) to start from
        self.n_iterations = 0         # linear solves, all solves together
        self.last_step = None         # what the last linear solve said (_linear_step)
        self._start = 1.0             # c of the cold start
        self._blocks = self._measure = None
        self._warned_monotone = False
        self._stream = None
        self._log = None

    # --- hooks ----------------------------------------------------------------------
    def _solve_linear(self, coefficient, tau=None, direction=None, load=None) -> None:
        """Solve with the law elements' operator c K + tau g g^T and load `load` g (g = direction (m, n) local rows,
        load and tau one value per element; None: 0); `_solution()` is the result."""
        raise NotImplementedError

    def _solution(self) -> np.ndarray:
        """V of the last linear solve (or the start), full numbering."""
        raise NotImplementedError

    def _local(self, values) -> np.ndarray:
        """V dofs (m, n) of the law elements of a full-numbering vector."""
        raise NotImplementedError

    def _linear_quadratic(self, difference, laws_part) -> float:
        """D^T A D of a full-numbering difference D with the operator A of the last solve without its law elements,
        whose share of the assembled matrix is laws_part."""
        raise NotImplementedError

    def _tolerance(self) -> float:
        """Stop level of the flux error."""
        raise NotImplementedError

    def _change_tolerance(self) -> float:
        """Stop level of the field change."""
        return self._tolerance()

    def _current_driven(self) -> bool:
        """The last linear solve had no voltage difference among its held dofs (module docstring, Start)."""
        return False

    def _settled(self) -> bool:
        """What else has to converge with the laws (the port currents of an external circuit) did."""
        return True

    def _label(self) -> str:
        raise NotImplementedError

    def _stream_label(self) -> str:
        """Physics name of the iteration log."""
        raise NotImplementedError

    # --- element quantities -------------------------------------------------------
    def _field(self, local, stiffness) -> np.ndarray:
        """Element field e of local dofs with stiffness = K local."""
        return np.sqrt(np.maximum(np.einsum('mn,mn->m', local, stiffness), 0.0) / self._measure)

    def _times_blocks(self, local) -> np.ndarray:
        return np.einsum('mij,mj->mi', self._blocks, local)

    @staticmethod
    def _clamped(field) -> np.ndarray:
        """Field the laws are read at: at least FIELD_FLOOR x the largest one."""
        return np.maximum(field, max(FIELD_FLOOR * float(field.max()), 1e-100))

    # --- one iteration -------------------------------------------------------------
    def _linear_step(self, point=None, coefficient=None) -> dict:
        """One linear solve at the local dofs `point` (None: with `coefficient`, else the cold start's, without tangent)
        and what the solution says: the next point, the convergence measures, the field and flux, and the linearisation
        it used."""
        laws = self.laws
        if self.solves_left <= 0:
            raise SolveLimitReached
        # the cold start under current drives only: the flux is right, the field may lie far below the law's
        flux_start = False
        if point is None:
            cold = coefficient is None
            if cold:
                coefficient = np.full(len(laws), self._start)
            slope = np.zeros(len(laws))
            direction = None
            old_field = np.ones(len(laws))   # unused: every term with it has the factor slope
            self._solve_linear(coefficient)
            flux_start = cold and self._current_driven()
        else:
            direction = self._times_blocks(point)
            old_field = self._clamped(self._field(point, direction))
            coefficient = laws.used_values(old_field)
            slope = np.maximum(laws.slope(old_field), MINIMUM_SLOPE)
            tau = slope * coefficient / (self._measure * old_field ** 2)
            self._solve_linear(coefficient, tau, direction, slope * coefficient)
        self.n_iterations += 1
        self.solves_left -= 1
        local = self._local(self._solution())
        stiffness = self._times_blocks(local)
        field = self._field(local, stiffness)
        flux = coefficient[:, None] * stiffness
        along = np.zeros(len(laws))   # s = g . u / |K|
        change = math.inf
        largest = float(field.max())
        if direction is not None:
            along = np.einsum('mn,mn->m', direction, local) / self._measure
            flux += (slope * coefficient * (along / old_field ** 2 - 1.0))[:, None] * direction
            difference = local - point
            change = float(self._field(difference, self._times_blocks(difference)).max())
            size = max(largest, self._reference_field)
            change = change / size if size > 0.0 else (0.0 if change == 0.0 else math.inf)
        if not np.isfinite(local).all():
            raise NonFiniteSolution(f'{self._label()}: the solve with a field-dependent coefficient gave non-finite '
                                    'potentials (a nearly singular operator)')
        step = {'field': field, 'flux': flux, 'stiffness': stiffness, 'coefficient': coefficient, 'slope': slope,
                'old_field': old_field, 'direction': direction, 'change': change}
        self.last_step = step
        if largest == 0.0:
            step.update(point=local, flux_error=0.0, reversed=0.0)
            return step
        read = self._clamped(field)
        with np.errstate(all='ignore'):
            error = float(np.abs(laws.values(read)[:, None] * stiffness - flux).sum())
            scale = float(np.abs(flux).sum())
            carried = coefficient * (field ** 2 + slope * (along ** 2 / old_field ** 2 - along)) / read
        size = max(scale, self._reference_flux)
        step['flux_error'] = 0.0 if error == 0.0 else (error / size if size > 0.0 and math.isfinite(error)
                                                       else math.inf)
        backward = ~(carried > 0.0) & (field > 0.0)
        step['reversed'] = float(np.abs(flux[backward]).sum()) / scale if scale > 0.0 else 0.0
        upper = laws.field_above(carried, read) if flux_start else read
        target = np.where(backward, np.minimum(old_field, read),   # a reversed flux: no larger field than before
                          laws.field_of_flux(np.where(carried > 0.0, carried, 1.0), upper))
        step['point'] = local * (target / read if flux_start else np.minimum(target / read, 1.0))[:, None]
        return step

    def _record(self, iteration, step) -> bool:
        """Log the iteration; True when converged (also without any field in the laws)."""
        tolerance = self._tolerance()
        if self._log is not None and math.isfinite(step['flux_error']):
            if self._stream is None:
                self._stream = IterationStream(
                    f'{self._stream_label()}/field_law', self._stream_label(), 'solving the field-dependent material',
                    'Newton iteration on field and flux',
                    'relative flux error sum |c(E) E - linearised flux| / sum |flux|', tolerance=tolerance)
            self._log.add(self._stream, iteration, step['flux_error'])
        return self._settled() and (step['field'].max() == 0.0 or (
            step['flux_error'] <= tolerance and step['change'] <= self._change_tolerance()))

    def monotone_warning(self, field) -> str:
        """Text when the flux of a law falls with |E| somewhere up to 1.5 times the solved `field` (sampled); '' when
        none does or once it was given."""
        name = '' if self._warned_monotone else self.laws.decreases_somewhere(field)
        if not name:
            return ''
        self._warned_monotone = True
        return (f'{name}: value x |E| falls with |E| somewhere below 1.5 times the solved field, so the model can have '
                'several solutions; the one found is on a rising branch, others were not looked for')

    # --- solve ----------------------------------------------------------------------
    def _iterate(self) -> tuple:
        """(last step, converged): warm start, cold start, where that stalls the line search to HANDOVER_ERROR, a
        smoothing solve and the iteration again; line search to the end."""
        iteration = 0
        if self.warm:
            point = self._local(self._solution())
            if np.ptp(point, axis=1).max() > 0.0:
                for _ in range(WARM_ITERATIONS):
                    step = self._linear_step(point)
                    iteration += 1
                    if self._record(iteration, step):
                        return step, True
                    if step['reversed'] > self._reversed_limit:
                        break
                    point = step['point']
        step = self._linear_step()
        iteration += 1
        if step['field'].max() == 0.0 and self._settled():
            return step, True
        step, converged, values, iteration, stalled = self._walk(step['point'], iteration)
        if converged:
            return step, True
        if values is None:   # the law overflows at every step so far
            values = self._solution().copy()
        if stalled:
            step, converged, values, iteration = self._line_search(values, iteration, HANDOVER_ERROR)
            if converged:
                return step, True
            step = self._linear_step(coefficient=self._smoothed_coefficient(values))
            step, converged, better, iteration, _ = self._walk(step['point'], iteration + 1, limit=1.0)
            if converged:
                return step, True
            values = values if better is None else better
        return self._line_search(values, iteration)[:2]

    def _smoothed_coefficient(self, values) -> np.ndarray:
        """c of the laws at `values`, raised to one common small value where next to nothing flows: a linear solve with
        it gives such regions (a cavity inside an electrode, the far side of a blocking layer) a smooth field."""
        local = self._local(values)
        field = self._clamped(self._field(local, self._times_blocks(local)))
        coefficient = self.laws.used_values(field)
        return np.maximum(coefficient, SMOOTHED_FRACTION * coefficient[np.argmax(coefficient * field)])

    def _walk(self, point, iteration, limit=math.inf) -> tuple:
        """(last step, converged, values of the smallest flux error or None, iteration, stalled) of at most
        COLD_ITERATIONS steps of the module's iteration from the local dofs `point`; ends early when stalled
        (STALLED_ITERATIONS successive steps with much reversed flux) or at a flux error above `limit`."""
        best_error, best, stalled = math.inf, None, 0
        for _ in range(COLD_ITERATIONS):
            step = self._linear_step(point)
            iteration += 1
            if self._record(iteration, step):
                return step, True, best, iteration, False
            if step['flux_error'] < best_error:
                best_error, best = step['flux_error'], self._solution().copy()
            if step['flux_error'] > limit:
                break
            stalled = stalled + 1 if step['reversed'] > STALLED_FRACTION else 0
            if stalled >= STALLED_ITERATIONS:
                break
            point = step['point']
        return step, False, best, iteration, stalled >= STALLED_ITERATIONS

    def _line_search(self, values, iteration, handover=0.0) -> tuple:
        """(last step, converged, values, iteration) of plain Newton from full-numbering `values`, each step scaled to
        the minimum of the energy along it; ends at a flux error <= handover."""
        for _ in range(LINE_SEARCH_ITERATIONS):
            point = self._local(values)
            step = self._linear_step(point)
            iteration += 1
            if self._record(iteration, step):
                return step, True, values, iteration
            length = self._step_length(point, self._solution() - values, step)
            if length == 0.0:   # no descent left at rounding level, or a law whose flux falls with E
                break
            values = values + length * (self._solution() - values)
            if step['flux_error'] <= handover:
                break
        return step, False, values, iteration

    def _step_length(self, point, difference, step) -> float:
        """alpha > 0 with dPhi/dalpha = 0 of the energy Phi(u + alpha D), D = `difference`: with A the operator without
        the laws, f the linearised flux of the solved system,
        dPhi/dalpha = (alpha - 1) D^T A D - sum D . f + sum c(e_alpha) D . K (u + alpha D); 0.0 without a descent."""
        laws, scale = self.laws, self._flux_scale
        local = self._local(difference)
        square = np.einsum('mn,mn->m', local, self._times_blocks(local))
        cross = np.einsum('mn,mn->m', local, step['direction'])
        start = np.einsum('mn,mn->m', point, step['direction'])
        coefficient, slope, old_field = step['coefficient'], step['slope'], step['old_field']
        linear = max(self._linear_quadratic(difference, scale * float(
            (coefficient * (square + slope * cross ** 2 / (self._measure * old_field ** 2))).sum())), 0.0)
        work = scale * float(np.einsum('mn,mn->', local, step['flux']))

        def derivative(alpha):
            with np.errstate(all='ignore'):
                field = np.sqrt(np.maximum(start + 2.0 * alpha * cross + alpha ** 2 * square, 0.0) / self._measure)
                value = (alpha - 1.0) * linear - work + scale * float(
                    (laws.values(self._clamped(field)) * (cross + alpha * square)).sum())
            return value if math.isfinite(value) else math.inf

        if not derivative(0.0) < 0.0:
            return 0.0
        low, high = 0.0, 1.0
        while derivative(high) < 0.0:
            low, high = high, 2.0 * high
            if high > 1e12:
                return low
        if low == 0.0:
            low = 0.5 * high
            while derivative(low) >= 0.0:
                low, high = 0.5 * low, low
                if low < 1e-30:
                    return 0.0
        for _ in range(30):
            middle = 0.5 * (low + high)
            if derivative(middle) < 0.0:
                low = middle
            else:
                high = middle
        return 0.5 * (low + high)


def unit_blocks(geometry, elements, n_local, order, dimensions, axisymmetric=False, geometry_order=1) -> tuple:
    """(K (m, n, n) = int grad phi_i . grad phi_j, measure (m,)) of mesh elements by the rule of the stiffness assembly
    (triangles x r axisymmetric, geometry_order 2: curved ones isoparametric; tetrahedra straight). geometry: the mesh
    or a moving mesh's view."""
    if dimensions == 3:
        return _unit_blocks_3d(geometry, elements, n_local, order)
    return _unit_blocks_2d(geometry, elements, n_local, order, axisymmetric, geometry_order)


def _unit_blocks_2d(geometry, elements, n_local, order, axisymmetric, geometry_order) -> tuple:
    """(K (m, n, n), measure (m,)) of triangles: int grad phi_i . grad phi_j dA (x r axisymmetric)."""
    blocks, measure = np.empty((len(elements), n_local, n_local)), np.empty(len(elements))
    curved = (curved_elements(geometry, elements) if geometry_order == 2
              else np.zeros(len(elements), dtype=bool))
    degree = 2 * (order - 1) + int(axisymmetric)
    for selected, rule_degree in ((~curved, max(degree, 2)), (curved, max(degree, CURVED_DEGREE))):
        positions = np.flatnonzero(selected)
        rule = triangle_rule(rule_degree)
        reference = lagrange_basis(order, rule.points)[1]
        for start in range(0, len(positions), _CHUNK_ELEMENTS):
            chunk = positions[start:start + _CHUNK_ELEMENTS]
            shape = element_geometry(geometry, elements[chunk], rule.points, geometry_order)
            weights = rule.weights[None, :] * shape.determinant
            if axisymmetric:
                weights = weights * shape.points[..., 0]
            gradients = physical_gradients(reference, shape.inverse)
            blocks[chunk] = _tensor_blocks(gradients, gradients, np.eye(2), weights)
            measure[chunk] = weights.sum(axis=1)
    return blocks, measure


def _unit_blocks_3d(geometry, elements, n_local, order) -> tuple:
    """(K (m, n, n), measure (m,)) of tetrahedra."""
    blocks, measure = np.empty((len(elements), n_local, n_local)), np.empty(len(elements))
    rule = tetrahedron_rule(max(2 * order - 2, 1))
    reference = lagrange_basis_3d(order, rule.points)[1]
    for start in range(0, len(elements), _CHUNK_ELEMENTS):
        chunk = slice(start, start + _CHUNK_ELEMENTS)
        shape = tetrahedron_geometry(geometry, elements[chunk])
        weights = np.abs(shape.determinant)[:, None] * rule.weights[None, :]
        gradients = piola_vectors_3d(reference, shape)
        blocks[chunk] = _tensor_blocks(gradients, gradients, np.eye(3), weights)
        measure[chunk] = weights.sum(axis=1)
    return blocks, measure
