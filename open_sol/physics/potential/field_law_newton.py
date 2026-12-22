"""Newton solve of the field laws J = c(|E|) E (field_law.FieldLaws: sigma_dc(|E|), eps_dc(|E|)) inside the static
potential solvers on triangles and tetrahedra: FieldLawNewton, driven by solver_fem.FEMPotentialMixin.

Discretisation. One c per element, at the element's root mean square field e = |E|_rms, e^2 = u^T K u / |K| (u the local
V dofs, K the unit stiffness int grad phi_i . grad phi_j, |K| the element measure, x r axisymmetric): the exact |E| on
linear elements. The operator, J = c E, q_joule and the material arrays all use this c. It makes the element energy
|K| int_0^e c(s) s ds, whose gradient is c K u; for a monotone law (c e rising with e) it is convex, so the discrete
problem has one solution.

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
Without any voltage difference among the held dofs (current drives only) that flux is the drive's whatever c and the
field is what the start got wrong, so the first point is the flux point, above the field too.

Convergence: sum |c(e) K u - f(u)| <= tolerance sum |f(u)| over the law elements (the flux the balance used against the
flux of the law at the solved field) and the change of the element fields <= tolerance x the largest one. A c many
decades off fails the first test however little V still moves. Not converged: the last linear state with a c of its own
is kept (its currents balance) and counted / reported as an unconverged solve."""
import math

import numpy as np

from ...core.constants import DTYPE
from ...core.iteration_log import IterationStream, active_log
from ...fem.assembly import _tensor_blocks, blocks_csr, scatter_local
from ...fem.elements import curved_elements, element_geometry, lagrange_basis, physical_gradients
from ...fem.elements3d import lagrange_basis_3d, piola_vectors_3d, tetrahedron_geometry
from ...fem.quadrature import CURVED_DEGREE, triangle_rule
from ...fem.quadrature3d import tetrahedron_rule
from .field_law import FieldLaws

WARM_ITERATIONS = 10
COLD_ITERATIONS = 60
LINE_SEARCH_ITERATIONS = 100
STALLED_ITERATIONS = 8           # successive cold iterations with reversed flux that call the line search early
STALLED_FRACTION = 0.1           # flux share of reversed elements that counts as such
SMOOTHED_FRACTION = 1e-6         # x c where the largest flux is: smallest c of the smoothing solve
HANDOVER_ERROR = 1e-2            # flux error at which the line search hands back to the iteration above
TOLERANCE = 1e-6                 # flux error and field change (float64 linear solver)
SINGLE_TOLERANCE = 1e-3          # with a float32 linear solver: about the most its rounding allows
ITERATIVE_FACTOR = 1e3           # x the relative tolerance of an iterative linear solver: its share of the stop level
MAXIMUM_TOLERANCE = 1e-2
START_FRACTION = 1e-6            # x the smallest linear coefficient: c of the cold start
FLOOR_FRACTION = 1e-30           # x the largest linear coefficient: smallest c of a law (0 at E = 0 is singular)
SINGLE_FLOOR_FRACTION = 1e-12    # the same with a float32 linear solver
FIELD_FLOOR = 1e-9               # x the largest law field: |E| the laws are linearised at where the field is ~0
MINIMUM_SLOPE = -0.9             # m is not taken lower while iterating (the tangent stays positive definite)
REVERSED_FRACTION = 0.01         # flux share of reversed elements that sends a warm start back to the cold one
_CHUNK_ELEMENTS = 4096


class _LawDofs:
    """The dofs of the law elements in the assembly numbering (kept: fem.assembly keeps the pattern per object)."""

    def __init__(self, element_dofs, n_dofs):
        self.element_dofs = element_dofs
        self.n_dofs = n_dofs
        self.rows = np.arange(len(element_dofs))


class FieldLawNewton:
    """The field laws of one FEM potential solver and their Newton solve: `start_tensor` (the operator assembled at
    finalize), `solve` (assemble / solve to convergence; the solver's _tensor and the material arrays then hold the
    solved c). Registers itself as the system's extra_operator (the tangent term)."""

    def __init__(self, solver):
        system = solver.system
        if system.extra_operator is not None:
            raise RuntimeError(f'{system.label()}: field laws need the extra operator term of the system')
        self.solver = solver
        self.system = system
        self.laws = None
        self._law_list = []
        self.warm = False             # system.values hold a solution (or a seed) to start from
        self.n_unconverged = 0
        self.last_warning = None
        self.last_converged = True
        self.n_iterations = 0         # linear solves, all solves together
        self.n_law_solves = 0
        self.last_iterations = 0
        self._base = None             # coefficient tensor with 0 in the law elements
        self._start = 1.0
        self._assembled = None        # c of the last assembly made without a tangent term
        self._blocks = self._measure = self._geometry = None
        self._tangent = None          # (tau, g) of the next assembly, scaled
        self._dofs = None
        self._warned_monotone = False
        self._stream = None
        self._log = None
        system.extra_operator = self._tangent_operator

    def add(self, law) -> None:
        """Take over a FieldLaw (elements inside the window only) before the first solve."""
        if not self.system.window_elements[law.elements].all():
            raise ValueError(f"{self.system.label()}: field law '{law.name}' holds elements outside the window")
        self._law_list.append(law)
        self.laws = FieldLaws(self._law_list)
        self._base = None
        self.warm = False
        self.system.operator_dirty = True

    # --- operator ---------------------------------------------------------------
    @property
    def _scale(self) -> float:
        return self.solver.spec.coefficient_scale

    def _single(self) -> bool:
        return self.system._solve_dtype() == np.float32

    def _refresh_base(self) -> None:
        """The other materials' tensor; from it the start coefficient and the floor of the laws."""
        solver, system, elements = self.solver, self.system, self.laws.elements
        if solver.motional is not None or solver._temperature_gradient is not None \
                or solver._resistivity_change is not None or solver.infinite is not None:
            raise NotImplementedError(f'{system.label()}: a field-dependent coefficient solved in the physics takes no '
                                      'motional EMF, Seebeck current, piezoresistive change or infinite elements')
        base = np.array(solver._operator_tensor(), dtype=np.float64)
        off_diagonal = base[elements] * (1.0 - np.eye(base.shape[1]))
        if off_diagonal.any():
            raise NotImplementedError(f'{system.label()}: a field-dependent coefficient is isotropic; its material '
                                      'also has an off-diagonal component')
        base[elements] = 0.0
        diagonal = np.einsum('mii->mi', base)[system.window_elements] / self._scale
        conducting = diagonal[diagonal > 0.0]
        smallest, largest = (float(conducting.min()), float(conducting.max())) if conducting.size else (None, 1.0)
        self._start = 1.0 if smallest is None else START_FRACTION * smallest
        self.laws.floor = (SINGLE_FLOOR_FRACTION if self._single() else FLOOR_FRACTION) * largest
        self._base = base
        self._assembled = None

    def _tensor(self, coefficient) -> np.ndarray:
        tensor = self._base.copy()
        for axis in range(tensor.shape[1]):
            tensor[self.laws.elements, axis, axis] = coefficient * self._scale
        return tensor

    def start_tensor(self) -> np.ndarray:
        """The tensor of the cold start (rebuild_operator: the assembly at finalize)."""
        self._refresh_base()
        self._tangent = None
        coefficient = np.full(len(self.laws), self._start)
        self._assembled = coefficient
        return self._tensor(coefficient)

    def _assemble(self, coefficient, tangent=None) -> None:
        """Operator at c per law element and the tangent (tau, g) (None: 0); the last one is kept when it repeats."""
        system, solver = self.system, self.solver
        if (tangent is None and not system.operator_dirty and self._assembled is not None
                and np.array_equal(self._assembled, coefficient)):
            return
        self._assembled = None
        self._tangent = tangent
        solver._tensor = self._tensor(coefficient)
        try:
            solver._assemble(solver._tensor)
        except ValueError as error:
            raise ValueError(f'{error} (with the field-dependent value between {coefficient.min():.3g} and '
                             f'{coefficient.max():.3g} at this point of the nonlinear solve: a part held only through '
                             'such a layer needs a voltage reference of its own when the layer blocks completely)'
                             ) from error
        finally:
            self._tangent = None
        if tangent is None:
            self._assembled = coefficient.copy()

    def _tangent_operator(self, elements, element_dofs, n_dofs, tensor):
        """FEMDiffusionSystemCommon.extra_operator: sum tau g g^T over the law elements, zero blocks without a tangent
        (so the summed pattern never changes)."""
        positions = np.minimum(np.searchsorted(elements, self.laws.elements), len(elements) - 1)
        if not np.array_equal(elements[positions], self.laws.elements):
            raise RuntimeError(f'{self.system.label()}: a field-law element is not in the assembly')
        local = element_dofs[positions]
        if self._dofs is None or self._dofs.n_dofs != n_dofs or not np.array_equal(self._dofs.element_dofs, local):
            self._dofs = _LawDofs(local, n_dofs)
        if self._tangent is None:
            blocks = np.zeros(local.shape + local.shape[1:])
        else:
            tau, direction = self._tangent
            blocks = (tau[:, None] * direction)[:, :, None] * direction[:, None, :]
        return blocks_csr(self._dofs, self._dofs.rows, blocks)

    # --- element quantities -------------------------------------------------------
    def _update_geometry(self) -> None:
        """Unit stiffness blocks (n, n_local, n_local) and measures of the law elements, by the rule of the assembly;
        kept while the geometry (a moving mesh's view) repeats."""
        geometry = self.system.geometry
        if self._geometry is geometry:
            return
        build = _unit_blocks_3d if len(self.solver._axes) == 3 else _unit_blocks_2d
        self._blocks, self._measure = build(self.system, geometry, self.laws.elements)
        self._geometry = geometry

    def _local(self, values) -> np.ndarray:
        """V dofs of the law elements of a full-numbering vector."""
        return values[self.system.full.element_dofs[self.laws.elements]]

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
        laws, system = self.laws, self.system
        # the cold start under current drives only: the flux is right, the field may lie far below the law's
        flux_start = False
        if point is None:
            cold = coefficient is None
            if cold:
                coefficient = np.full(len(laws), self._start)
            slope = np.zeros(len(laws))
            direction = None
            old_field = np.ones(len(laws))   # unused: every term with it has the factor slope
            self._assemble(coefficient)
            self.solver._linear_solve()
            flux_start = cold and not np.any(system._lift)
        else:
            direction = self._times_blocks(point)
            old_field = self._clamped(self._field(point, direction))
            coefficient = laws.used_values(old_field)
            slope = np.maximum(laws.slope(old_field), MINIMUM_SLOPE)
            tau = slope * coefficient / (self._measure * old_field ** 2)
            self._assemble(coefficient, (tau * self._scale, direction))
            local_load = (self._scale * slope * coefficient)[:, None] * direction
            self.solver._linear_solve(scatter_local(system.values.size, system.full.element_dofs[laws.elements],
                                                    local_load))
        self.n_iterations += 1
        local = self._local(system.values)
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
            change = change / largest if largest > 0.0 else (0.0 if change == 0.0 else math.inf)
        if not np.isfinite(local).all():
            raise RuntimeError(f'{system.label()}: the solve with a field-dependent coefficient gave non-finite '
                               'potentials (a nearly singular operator)')
        step = {'field': field, 'flux': flux, 'coefficient': coefficient, 'slope': slope, 'old_field': old_field,
                'direction': direction, 'change': change}
        if largest == 0.0:
            step.update(point=local, flux_error=0.0, reversed=0.0)
            return step
        read = self._clamped(field)
        with np.errstate(all='ignore'):
            error = float(np.abs(laws.values(read)[:, None] * stiffness - flux).sum())
            scale = float(np.abs(flux).sum())
            carried = coefficient * (field ** 2 + slope * (along ** 2 / old_field ** 2 - along)) / read
        step['flux_error'] = 0.0 if error == 0.0 else (error / scale if scale > 0.0 and math.isfinite(error)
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
                    f'{self.solver.name}/field_law', self.solver.name, 'solving the field-dependent material',
                    'Newton iteration on field and flux',
                    'relative flux error sum |c(E) E - linearised flux| / sum |flux|', tolerance=tolerance)
            self._log.add(self._stream, iteration, step['flux_error'])
        return step['field'].max() == 0.0 or (step['flux_error'] <= tolerance and step['change'] <= tolerance)

    def _tolerance(self) -> float:
        """Stop level of flux error and field change: no smaller than the linear solver can deliver."""
        linear = getattr(self.system.linear_solver, 'tolerance', None)   # iterative back ends only
        linear = float(linear) if isinstance(linear, (int, float)) else 0.0
        return min(max(SINGLE_TOLERANCE if self._single() else TOLERANCE, ITERATIVE_FACTOR * linear), MAXIMUM_TOLERANCE)

    # --- solve ----------------------------------------------------------------------
    def solve(self) -> None:
        """Solve at the present inputs; the system then holds the solution (its reactions balance), the solver's _tensor
        and the material arrays the coefficient of the law at it."""
        if self.system.operator_dirty or self._base is None:   # dirty until the next assembly
            self._refresh_base()
        self._update_geometry()
        self._log = active_log()
        self.n_law_solves += 1
        start_count = self.n_iterations
        step, converged = self._iterate()
        self.last_iterations = self.n_iterations - start_count
        self.last_converged = converged
        largest = float(step['field'].max())
        if largest == 0.0:   # no drive reaches the laws: V is constant there whatever c
            values = self.laws.values(np.zeros(len(self.laws)))
            coefficient = np.where(np.isfinite(values), values, self._start)
        elif converged:
            field = self._clamped(step['field'])
            coefficient = self.laws.used_values(field)
            self.laws.check_solved(field, coefficient)
            self._warn_monotone(field)
        else:
            coefficient = self._keep_linear_state(step)
        self.warm = converged and largest > 0.0
        self.solver._tensor = self._tensor(coefficient)
        self.laws.store(np.maximum(coefficient, float(np.finfo(DTYPE).tiny)))

    def _iterate(self) -> tuple:
        """(last step, converged): warm start, cold start, where that stalls the line search to HANDOVER_ERROR, a
        smoothing solve and the iteration again; line search to the end."""
        iteration = 0
        if self.warm:
            point = self._local(self.system.values)
            if np.ptp(point, axis=1).max() > 0.0:
                for _ in range(WARM_ITERATIONS):
                    step = self._linear_step(point)
                    iteration += 1
                    if self._record(iteration, step):
                        return step, True
                    if step['reversed'] > REVERSED_FRACTION:
                        break
                    point = step['point']
        step = self._linear_step()
        iteration += 1
        if step['field'].max() == 0.0:
            return step, True
        step, converged, values, iteration, stalled = self._walk(step['point'], iteration)
        if converged:
            return step, True
        if values is None:   # the law overflows at every step so far
            values = self.system.values.copy()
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
                best_error, best = step['flux_error'], self.system.values.copy()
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
            length = self._step_length(point, self.system.values - values, step)
            if length == 0.0:   # no descent left at rounding level, or a law whose flux falls with E
                break
            values = values + length * (self.system.values - values)
            if step['flux_error'] <= handover:
                break
        return step, False, values, iteration

    def _step_length(self, point, difference, step) -> float:
        """alpha > 0 with dPhi/dalpha = 0 of the energy Phi(u + alpha D), D = `difference`: with A the operator without
        the laws, f the linearised flux of the solved system,
        dPhi/dalpha = (alpha - 1) D^T A D - sum D . f + sum c(e_alpha) D . K (u + alpha D); 0.0 without a descent."""
        system, laws, scale = self.system, self.laws, self._scale
        local = self._local(difference)
        square = np.einsum('mn,mn->m', local, self._times_blocks(local))
        cross = np.einsum('mn,mn->m', local, step['direction'])
        start = np.einsum('mn,mn->m', point, step['direction'])
        coefficient, slope, old_field = step['coefficient'], step['slope'], step['old_field']
        assembled = difference[system._full_ids(np.arange(system._matrix.shape[0]))]
        linear = float(assembled @ (system._matrix @ assembled)) - scale * float(
            (coefficient * (square + slope * cross ** 2 / (self._measure * old_field ** 2))).sum())
        linear = max(linear, 0.0)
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

    def _keep_linear_state(self, step) -> np.ndarray:
        """Not converged: one linear solve with the c of the last point, kept as the state (its currents balance, but c
        is not the law's value at its field); returns that c and counts / words the failure."""
        coefficient = step['coefficient']
        self._assemble(coefficient)
        self.solver._linear_solve()
        self.n_iterations += 1
        self.n_unconverged += 1
        names = ', '.join(law.name for law in self.laws.laws)
        self.last_warning = (
            f'{self.system.label()}: the Newton solve of the field-dependent {names} did not converge in '
            f'{self.last_iterations} linear solves (relative flux error {step["flux_error"]:.2e}, field change '
            f'{step["change"]:.2e}): the fields and currents shown do NOT satisfy the material law. Check that value x '
            '|E| rises smoothly with |E| (no jumps), and refine the mesh in that layer')
        return coefficient

    def _warn_monotone(self, field) -> None:
        if self._warned_monotone:
            return
        name = self.laws.decreases_somewhere(field)
        if name:
            self._warned_monotone = True
            self.solver.runtime_warnings.append(
                f'{name}: value x |E| falls with |E| somewhere below 1.5 times the solved field, so the model can have '
                'several solutions; the one found is on a rising branch, others were not looked for')

    def work_counters(self) -> dict:
        return {'field_law_solves': self.n_law_solves, 'field_law_iterations': self.n_iterations,
                'field_law_last_iterations': self.last_iterations, 'field_law_unconverged': self.n_unconverged}


def _unit_blocks_2d(system, geometry, elements) -> tuple:
    """(K (m, n, n), measure (m,)) of triangles: int grad phi_i . grad phi_j dA (x r axisymmetric)."""
    order, axisymmetric = system.order, system.axisymmetric
    n_local = system.full.element_dofs.shape[1]
    blocks, measure = np.empty((len(elements), n_local, n_local)), np.empty(len(elements))
    curved = (curved_elements(geometry, elements) if system.geometry_order == 2
              else np.zeros(len(elements), dtype=bool))
    degree = 2 * (order - 1) + int(axisymmetric)
    for selected, rule_degree in ((~curved, max(degree, 2)), (curved, max(degree, CURVED_DEGREE))):
        positions = np.flatnonzero(selected)
        rule = triangle_rule(rule_degree)
        reference = lagrange_basis(order, rule.points)[1]
        for start in range(0, len(positions), _CHUNK_ELEMENTS):
            chunk = positions[start:start + _CHUNK_ELEMENTS]
            shape = element_geometry(geometry, elements[chunk], rule.points, system.geometry_order)
            weights = rule.weights[None, :] * shape.determinant
            if axisymmetric:
                weights = weights * shape.points[..., 0]
            gradients = physical_gradients(reference, shape.inverse)
            blocks[chunk] = _tensor_blocks(gradients, gradients, np.eye(2), weights)
            measure[chunk] = weights.sum(axis=1)
    return blocks, measure


def _unit_blocks_3d(system, geometry, elements) -> tuple:
    """(K (m, n, n), measure (m,)) of tetrahedra."""
    n_local = system.full.element_dofs.shape[1]
    blocks, measure = np.empty((len(elements), n_local, n_local)), np.empty(len(elements))
    rule = tetrahedron_rule(max(2 * system.order - 2, 1))
    reference = lagrange_basis_3d(system.order, rule.points)[1]
    for start in range(0, len(elements), _CHUNK_ELEMENTS):
        chunk = slice(start, start + _CHUNK_ELEMENTS)
        shape = tetrahedron_geometry(geometry, elements[chunk])
        weights = np.abs(shape.determinant)[:, None] * rule.weights[None, :]
        gradients = piola_vectors_3d(reference, shape)
        blocks[chunk] = _tensor_blocks(gradients, gradients, np.eye(3), weights)
        measure[chunk] = weights.sum(axis=1)
    return blocks, measure
