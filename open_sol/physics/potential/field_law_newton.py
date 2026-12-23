"""Newton solve of the field laws J = c(|E|) E (field_law.FieldLaws: sigma_dc(|E|), eps_dc(|E|)) inside the static
potential solvers on triangles and tetrahedra: FieldLawNewton, driven by solver_fem.FEMPotentialMixin. The iteration
(discretisation, flux / field points, starts, line search, convergence) is field_law_iteration.FieldLawIteration; here
its linear solves on the solver's FEMDiffusionSystem: c K joins the coefficient tensor, tau g g^T the system's
extra_operator, m c g the load. Not converged: the last linear state with a c of its own is kept (its currents balance)
and counted / reported as an unconverged solve."""
import numpy as np

from ...core.constants import DTYPE
from ...core.iteration_log import active_log
from ...fem.assembly import blocks_csr, scatter_local
from .field_law import FieldLaws
from .field_law_iteration import FLOOR_FRACTION, START_FRACTION, FieldLawIteration, LawDofs, unit_blocks

TOLERANCE = 1e-6                 # flux error and field change (float64 linear solver)
SINGLE_TOLERANCE = 1e-3          # with a float32 linear solver: about the most its rounding allows
ITERATIVE_FACTOR = 1e3           # x the relative tolerance of an iterative linear solver: its share of the stop level
MAXIMUM_TOLERANCE = 1e-2
SINGLE_FLOOR_FRACTION = 1e-12    # FLOOR_FRACTION with a float32 linear solver


class FieldLawNewton(FieldLawIteration):
    """The field laws of one FEM potential solver and their Newton solve: `start_tensor` (the operator assembled at
    finalize), `solve` (assemble / solve to convergence; the solver's _tensor and the material arrays then hold the
    solved c). Registers itself as the system's extra_operator (the tangent term)."""

    def __init__(self, solver):
        super().__init__()
        system = solver.system
        if system.extra_operator is not None:
            raise RuntimeError(f'{system.label()}: field laws need the extra operator term of the system')
        self.solver = solver
        self.system = system
        self._law_list = []
        self.n_unconverged = 0
        self.last_warning = None
        self.last_converged = True
        self.n_law_solves = 0
        self.last_iterations = 0
        self._base = None             # coefficient tensor with 0 in the law elements
        self._assembled = None        # c of the last assembly made without a tangent term
        self._geometry = None         # the geometry _blocks and _measure belong to
        self._tangent = None          # (tau, g) of the next assembly, scaled
        self._dofs = None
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
    def _flux_scale(self) -> float:
        return self.solver.spec.coefficient_scale

    def _single(self) -> bool:
        return self.system._solve_dtype() == np.float32

    def _refresh_base(self) -> None:
        """The other materials' tensor; from it the start coefficient and the floor of the laws."""
        solver, system, elements = self.solver, self.system, self.laws.elements
        if solver.motional is not None or solver._temperature_gradient is not None \
                or solver._resistivity_change is not None or solver._galvanomagnetic is not None \
                or solver.infinite is not None:
            raise NotImplementedError(f'{system.label()}: a field-dependent coefficient solved in the physics takes no '
                                      'motional EMF, Seebeck current, piezoresistive change, Hall effect, '
                                      'anisotropic magnetoresistance or infinite elements')
        base = np.array(solver._operator_tensor(), dtype=np.float64)
        off_diagonal = base[elements] * (1.0 - np.eye(base.shape[1]))
        if off_diagonal.any():
            raise NotImplementedError(f'{system.label()}: a field-dependent coefficient is isotropic; its material '
                                      'also has an off-diagonal component')
        base[elements] = 0.0
        diagonal = np.einsum('mii->mi', base)[system.window_elements] / self._flux_scale
        conducting = diagonal[diagonal > 0.0]
        smallest, largest = (float(conducting.min()), float(conducting.max())) if conducting.size else (None, 1.0)
        self._start = 1.0 if smallest is None else START_FRACTION * smallest
        self.laws.floor = (SINGLE_FLOOR_FRACTION if self._single() else FLOOR_FRACTION) * largest
        self._base = base
        self._assembled = None

    def _tensor(self, coefficient) -> np.ndarray:
        tensor = self._base.copy()
        for axis in range(tensor.shape[1]):
            tensor[self.laws.elements, axis, axis] = coefficient * self._flux_scale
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
            self._dofs = LawDofs(local, n_dofs)
        if self._tangent is None:
            blocks = np.zeros(local.shape + local.shape[1:])
        else:
            tau, direction = self._tangent
            blocks = (tau[:, None] * direction)[:, :, None] * direction[:, None, :]
        return blocks_csr(self._dofs, self._dofs.rows, blocks)

    # --- FieldLawIteration hooks ----------------------------------------------------
    def _solve_linear(self, coefficient, tau=None, direction=None, load=None) -> None:
        if direction is None:
            self._assemble(coefficient)
            self.solver._linear_solve()
            return
        system = self.system
        self._assemble(coefficient, (tau * self._flux_scale, direction))
        self.solver._linear_solve(scatter_local(system.values.size, system.full.element_dofs[self.laws.elements],
                                                (self._flux_scale * load)[:, None] * direction))

    def _solution(self) -> np.ndarray:
        return self.system.values

    def _local(self, values) -> np.ndarray:
        return values[self.system.full.element_dofs[self.laws.elements]]

    def _linear_quadratic(self, difference, laws_part) -> float:
        system = self.system
        assembled = difference[system._full_ids(np.arange(system._matrix.shape[0]))]
        return float(assembled @ (system._matrix @ assembled)) - laws_part

    def _current_driven(self) -> bool:
        return not np.any(self.system._lift)

    def _label(self) -> str:
        return self.system.label()

    def _stream_label(self) -> str:
        return self.solver.name

    def _update_geometry(self) -> None:
        """Unit stiffness blocks and measures of the law elements; kept while the geometry (a moving mesh's view)
        repeats."""
        system = self.system
        geometry = system.geometry
        if self._geometry is geometry:
            return
        n_local = system.full.element_dofs.shape[1]
        if len(self.solver._axes) == 3:
            self._blocks, self._measure = unit_blocks(geometry, self.laws.elements, n_local, system.order, 3)
        else:
            self._blocks, self._measure = unit_blocks(geometry, self.laws.elements, n_local, system.order, 2,
                                                      system.axisymmetric, system.geometry_order)
        self._geometry = geometry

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
            warning = self.monotone_warning(field)
            if warning:
                self.solver.runtime_warnings.append(warning)
        else:
            coefficient = self._keep_linear_state(step)
        self.warm = converged and largest > 0.0
        self.solver._tensor = self._tensor(coefficient)
        self.laws.store(np.maximum(coefficient, float(np.finfo(DTYPE).tiny)))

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

    def work_counters(self) -> dict:
        return {'field_law_solves': self.n_law_solves, 'field_law_iterations': self.n_iterations,
                'field_law_last_iterations': self.last_iterations, 'field_law_unconverged': self.n_unconverged}
