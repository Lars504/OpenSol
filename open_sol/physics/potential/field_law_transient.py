"""Field laws sigma_dc(|E|) and eps_dc(|E|) inside electric_currents_transient: TransientFieldLaws, solved implicitly in
every step by the iteration of field_law_iteration.py; driven by solver_transient_fem.PotentialTransientFEMPhysics.

One step. The solver's conduction and capacitance operators G, C hold 0 for a law's coefficient; a linear partner (the
eps_dc beside a sigma_dc law, the sigma_dc beside an eps_dc law, dispersion poles, films, shells) stays in them. With
s = c0 / dt a step solves
    (G + s C) phi + sum [sigma(e) + s eps0 eps(e)] K phi = right-hand side + sum (w_n q_n + w_previous q_n-1) / dt
over the law elements: c(e) = sigma(e) + s eps0 eps(e) is one law of the element field e (field_law.SteppedFieldLaws)
and q = eps0 eps(e) K phi its local charge. The step's energy is the static one plus the quadratic term of s C, so it is
convex wherever c(e) e rises, and the shorter the step the more so. The laws and an external circuit converge together:
every linear solve goes through the circuit, and the port currents must have settled.

Charge, not eps dE / dt. The history of an eps_dc law is the local charge q of the committed points. The balance used
the linearised flux f of the last iteration, not c(e) K phi (they agree to the tolerance), so what is committed is the
charge that flux left: q_n+1 = (f - sigma(e) K phi) / s. The remainder of one step enters the next one and never adds
up, and conduction + displacement of all electrodes sum to zero to round-off. Without an eps_dc law f itself is the
conduction. The energy density of an eps_dc law is int E dD = eps0 (eps(e) e^2 - int_0^e eps(x) x dx), by Gauss
quadrature.

Accuracy near a zero of the drive: the law flux may be many decades below the capacitive currents the step cancels, so
its error is measured against at least CAPACITIVE_SHARE of them, and field changes against at least the last field.

Attempts evaluate and never store. A step that does not converge, a law that is negative or not finite at a trial field,
or a solution on a falling branch raises FieldNotConverged: the sub-step loop retakes it shorter and stops the run at
the smallest step. Accepted values go into the solver's host arrays (sigma, permittivity: J, q_joule, D) at once and
into the material arrays when fields are read (store)."""
import math
from collections import namedtuple

import numpy as np

from ...core.constants import DTYPE, EPS0
from ...core.iteration_log import active_log
from ...core.model_check import model_check_of
from ...core.sub_steps import FieldNotConverged
from ...fem.assembly import blocks_csr, scatter_local
from ...fem.diffusion import ReducedSplit, SlotSum
from .field_law import SteppedFieldLaws
from .field_law_iteration import (FLOOR_FRACTION, START_FRACTION, FieldLawIteration, LawDofs, NonFiniteSolution,
                                  SolveLimitReached, unit_blocks)

CONDUCTIVITY_LAW, PERMITTIVITY_LAW = 'sigma_dc', 'eps_dc'
CHANGE_TOLERANCE = 1e-3      # field change of a converged step: the flux error (nonlinear_tolerance) is the measure
CAPACITIVE_SHARE = 1e-6      # x the capacitive currents of the last field: the least law flux an error is relative to
MONOTONE_GROWTH = 1.5        # the laws are sampled for falling branches again when the field has grown by this
_ENERGY_POINTS, _ENERGY_WEIGHTS = (0.5 * (nodes + shift) for nodes, shift in
                                   zip(np.polynomial.legendre.leggauss(16), (1.0, 0.0)))   # on (0, 1)

# What the history keeps of a committed point (one row per eps_dc law element): the local charges q (m, n) [per depth /
# radian] and eps0 eps (m,)
LawPoint = namedtuple('LawPoint', 'charge permittivity')
# A solved step: its LawPoint, sigma (one per sigma_dc law element, None without), the element fields e of all law
# elements, the full-numbering conduction and displacement currents of the laws (the latter None without an eps_dc law
# and at the initial state) and the (factor, phi, eps0 eps) terms whose sum of factor eps0 eps E is the displacement
# current density
LawStep = namedtuple('LawStep', 'point sigma field conduction displacement rates')


class TransientFieldLaws:
    """The field laws of one PotentialTransientFEMPhysics (module docstring). The solver calls split at each host build,
    start / solve for the initial state and every attempt, commit at an accepted step, and reads energy, energy_density
    and displacement_density for its totals and fields."""

    def __init__(self, solver):
        self.solver = solver
        self._law_list = []
        self.laws = None              # SteppedFieldLaws of every law
        self.sigma = None             # solved sigma per sigma_dc law element, None before the initial state
        self.permittivity = None      # solved eps0 eps per eps_dc law element
        self.energy_density = None    # [J/m^3] per eps_dc law element of the committed state
        self.inputs_changed = False   # the other quantities a law reads changed since the last step
        self.n_steps = 0              # steps solved (rejected attempts too)
        self.n_iterations = 0         # their linear solves
        self.last_iterations = 0
        self._solve = None            # _LawSolve of the steps
        self._base = None             # (sigma, eps0 eps) (n_elements, d) of G and C: 0 in the laws' own coefficient
        self._bounds = None           # (host revision, scale, start coefficient, floor)
        self._rates = ()
        self._stored = True           # the material arrays hold the committed values
        self._sampled_field = 0.0     # largest field the laws were sampled for falling branches at

    # --- set-up ---------------------------------------------------------------------
    def add(self, law) -> None:
        solver = self.solver
        if solver._started:
            raise RuntimeError(f"{solver._label()}: field law '{law.name}' after the start of the run")
        if law.property_name not in (CONDUCTIVITY_LAW, PERMITTIVITY_LAW):
            raise ValueError(f"{solver._label()}: field law '{law.name}' gives {law.property_name!r}, not "
                             f'{CONDUCTIVITY_LAW} or {PERMITTIVITY_LAW}')
        if not solver.window[law.elements].all():
            raise ValueError(f"{solver._label()}: field law '{law.name}' holds elements outside the window")
        self._law_list.append(law)
        self.laws = SteppedFieldLaws(self._of(CONDUCTIVITY_LAW), self._of(PERMITTIVITY_LAW))
        self._solve = None

    def _of(self, property_name) -> tuple:
        return tuple(law for law in self._law_list if law.property_name == property_name)

    @property
    def names(self) -> str:
        return ', '.join(law.name for law in self._law_list)

    def conduction_elements(self) -> np.ndarray:
        laws = self.laws.conduction
        return np.zeros(0, dtype=np.int64) if laws is None else laws.elements

    def permittivity_elements(self) -> np.ndarray:
        laws = self.laws.permittivity
        return np.zeros(0, dtype=np.int64) if laws is None else laws.elements

    def state_input_masks(self, n_elements) -> dict:
        """{law name: (n_elements,) bool} of the laws that also read other state fields."""
        masks = {}
        for law in self._law_list:
            if law.inputs_from_state:
                masks[law.name] = np.zeros(n_elements, dtype=bool)
                masks[law.name][law.elements] = True
        return masks

    def reset(self) -> None:
        """Before the initial state."""
        self.sigma = self.permittivity = self.energy_density = None
        self._rates = ()
        self._stored = True
        self._sampled_field = 0.0

    def split(self, sigma, permittivity, poles, tensor, drude, ferro) -> tuple:
        """(sigma, eps0 eps) (n_elements, d) of G and C, 0 in the laws' own coefficient, and the host's (the solved
        values in the laws). NotImplementedError for what the laws do not go with."""
        conducting, polarising = self.conduction_elements(), self.permittivity_elements()
        solver = self.solver
        off = solver._layer_elements()
        poles_mask = None if poles is None else poles.elements_mask
        for present, text in (
                (tensor is not None, 'a piezoresistive conductivity change'),
                (ferro is not None, 'ferroelectric hysteresis (its own Newton iteration)'),
                (off is not None and off[self.laws.elements].any(), 'infinite elements in its material'),
                (drude is not None and drude[conducting].any(),
                 'drude_tau (its conduction is a relaxation term) beside a sigma_dc law'),
                (poles_mask is not None and poles_mask[polarising].any(),
                 'dielectric dispersion beside an eps_dc law')):
            if present:
                raise NotImplementedError(f'{solver._label()}: a field-dependent value solved in the physics '
                                          f'({self.names}) takes no {text}')
        base = []
        filled = []
        for values, elements, solved in ((sigma, conducting, self.sigma),
                                         (permittivity, polarising, self.permittivity)):
            linear, host = values.copy(), values.copy()
            linear[elements] = 0.0
            if solved is not None:
                host[elements] = solved[:, None]
            base.append(linear)
            filled.append(host)
        self._base = tuple(base)
        self._bounds = None
        return (*base, *filled)

    def _limits(self, host, scale) -> tuple:
        """(c of the cold start, smallest c of a law) beside the linear coefficients sigma + scale eps0 eps."""
        kept = self._bounds
        if kept is None or kept[:2] != (host.revision, scale):
            sigma, permittivity = self._base
            linear = (sigma + scale * permittivity)[self.solver.window]
            linear = linear[linear > 0.0]
            start, largest = (START_FRACTION * float(linear.min()), float(linear.max())) if linear.size else (1.0, 1.0)
            kept = self._bounds = (host.revision, scale, start, FLOOR_FRACTION * largest)
        return kept[2:]

    def _step_solve(self):
        if self._solve is None or self._solve.dofs is not self.solver.dofs:
            self._solve = _LawSolve(self.solver, self.laws)
        return self._solve

    # --- solves ------------------------------------------------------------------------
    def start(self, host, matrix, rhs, held, solve) -> tuple:
        """(phi, LawStep) of the stationary conduction at the start: the sigma_dc laws in G alone (matrix, rhs: reduced,
        of G). RuntimeError when it does not converge."""
        solver = self.solver
        laws = SteppedFieldLaws(self._of(CONDUCTIVITY_LAW))
        run = _LawSolve(solver, laws)
        run.start_coefficient, laws.floor = self._limits(host, 0.0)
        run.current_driven = solver.circuit is None and not held.any()
        try:
            step = run.run(host, matrix, rhs, held, None, solve, None, math.inf)
        except (FieldNotConverged, ValueError, NonFiniteSolution) as error:
            raise RuntimeError(f"{solver._label()}: initial 'stationary': {error}") from None
        finally:
            self.n_iterations += run.n_iterations
        field = run.solved_field(step)
        sigma, _ = laws.solved_values(field) if field.any() else (self._at_rest(laws.conduction), None)
        falling = laws.falling_flux(field, np.zeros(field.size)) if field.any() else ''
        if falling:
            raise RuntimeError(f"{solver._label()}: initial 'stationary': {falling}; start from 'rest'")
        return run.values, self.point_at(run.values, sigma, run.gathered(step['flux']))

    @staticmethod
    def _at_rest(laws) -> np.ndarray:
        """Values at |E| = 0 (0 where the law diverges there: nothing flows)."""
        values = laws.raw_values(np.zeros(len(laws)))
        return np.where(np.isfinite(values), values, 0.0)

    def point_at(self, values, sigma=None, conduction=None) -> LawStep:
        """The initial state as a LawStep: the charges of phi `values`; sigma None: at the fields of `values`."""
        laws = self.laws
        run = self._step_solve()
        local = run._local(values)
        stiffness = run._times_blocks(local)
        field = run._field(local, stiffness)
        at_rest = not field.any()
        read = field if at_rest else run._clamped(field)
        if at_rest:
            own, permittivity = (None if part is None else self._at_rest(part)
                                 for part in (laws.conduction, laws.permittivity))
        else:
            own, permittivity = laws.solved_values(read)
        sigma = own if sigma is None else sigma
        point = None
        if permittivity is not None:
            permittivity = EPS0 * np.where(permittivity > 0.0, permittivity, 1.0)   # 0 only at rest
            point = LawPoint(permittivity[:, None] * stiffness[laws.permittivity_rows], permittivity)
        if conduction is None:
            conduction = np.zeros(self.solver.dofs.n_dofs)
        return LawStep(point, sigma, read, conduction, None, ())

    def solve(self, host, matrix, rhs, held, scale, history, solve) -> tuple:
        """(phi, LawStep) of one step: matrix = G + s C and its right-hand side (reduced), held: the held values at its
        end, history: ((w / dt, phi, LawPoint), ...) of its past points. FieldNotConverged: retake it shorter."""
        solver, laws, run = self.solver, self.laws, self._step_solve()
        laws.rate = EPS0 * scale
        run.start_coefficient, laws.floor = self._limits(host, scale)
        elements = laws.elements
        last = run._times_blocks(run._local(solver.values))
        # the field and the capacitive currents of the committed state: what this step's rounding is relative to
        run._reference_field = float(run._field(run._local(solver.values), last).max())
        run._reference_flux = CAPACITIVE_SHARE * scale * float(np.abs(host.permittivity[elements].min(axis=1)[:, None]
                                                                      * last).sum())
        rows = laws.permittivity_rows
        load = None
        if rows.size:
            load = np.zeros(last.shape)
            for factor, _, point in history:
                load[rows] += factor * point.charge
        self.n_steps += 1
        count = run.n_iterations
        try:
            step = run.run(host, matrix, rhs, held, load, solve, solver.values, solver.max_iterations)
            field = run.solved_field(step)
            if field.any():
                own = (self._base[0][elements] + scale * self._base[1][elements]).min(axis=1)
                sigma, permittivity = laws.solved_values(field)
                falling = laws.falling_flux(field, own)
                if falling:
                    raise FieldNotConverged(f'{solver._label()}: {falling}')
            else:
                sigma, permittivity = (None if part is None else self._at_rest(part)
                                       for part in (laws.conduction, laws.permittivity))
        except (ValueError, NonFiniteSolution) as error:
            raise FieldNotConverged(str(error)) from None
        finally:
            self.last_iterations = run.n_iterations - count
            self.n_iterations += self.last_iterations
        flux = step['flux']
        if not rows.size:
            return run.values, LawStep(None, sigma, field, run.gathered(flux), None, ())
        conduction = flux.copy()
        conduction[rows] = 0.0
        if sigma is not None:   # elements with both laws
            both, own_rows, sigma_rows = np.intersect1d(rows, laws.conduction_rows, assume_unique=True,
                                                        return_indices=True)
            conduction[both] = sigma[sigma_rows, None] * step['stiffness'][both]
        displacement = flux - conduction   # s q of the eps_dc law elements, 0 in the others
        permittivity = np.where(permittivity > 0.0, permittivity, 1.0) * EPS0   # 0 only at rest
        point = LawPoint(displacement[rows] / scale, permittivity)
        rates = ((scale, run.values, permittivity),
                 *((-factor, values, past.permittivity) for factor, values, past in history))
        return run.values, LawStep(point, sigma, field, run.gathered(conduction), run.gathered(displacement - load),
                                   rates)

    # --- the committed state ---------------------------------------------------------------
    def check(self, step) -> None:
        """The laws' own range checks of a step about to be accepted, and the sampled search for falling branches."""
        laws = self.laws
        if not step.field.any():
            return
        if laws.conduction is not None:
            laws.conduction.check_ranges(step.sigma)
        if laws.permittivity is not None:
            laws.permittivity.check_ranges(step.point.permittivity / EPS0)
        largest = float(step.field.max())
        if largest > MONOTONE_GROWTH * self._sampled_field:
            self._sampled_field = largest
            text = self._step_solve().monotone_warning(step.field)
            if text:
                model_check_of(self.solver.domain).warn(f'{self.solver._label()}: {text}', key='field law branches')

    def commit(self, host, step) -> None:
        """The accepted step: its values into the host arrays, its energy density."""
        self._set(host, step.sigma, None if step.point is None else step.point.permittivity)
        self._rates = step.rates
        self._stored = False
        laws = self.laws.permittivity
        if laws is None:
            return
        field = step.field[self.laws.permittivity_rows]
        if not field.any():
            self.energy_density = np.zeros(field.size)
            return
        moment = np.zeros(field.size)
        for node, weight in zip(_ENERGY_POINTS, _ENERGY_WEIGHTS):
            moment += weight * node * laws.used_values(node * field)
        self.energy_density = field ** 2 * (step.point.permittivity - EPS0 * moment)

    def _set(self, host, sigma, permittivity) -> None:
        self.sigma, self.permittivity = sigma, permittivity
        if host is None:
            return
        if sigma is not None:
            host.sigma[self.conduction_elements()] = sigma[:, None]
        if permittivity is not None:
            host.permittivity[self.permittivity_elements()] = permittivity[:, None]

    def energy(self) -> float:
        """Stored energy of the eps_dc laws in the committed state (per depth / radian of the drawn window)."""
        if self.energy_density is None:
            return 0.0
        return float(self._step_solve()._measure[self.laws.permittivity_rows] @ self.energy_density)

    def displacement_density(self) -> np.ndarray:
        """(m, d) element means of dD/dt of the eps_dc law elements over the last accepted step, by its scheme."""
        solver, elements = self.solver, self.permittivity_elements()
        density = np.zeros((elements.size, solver.dimensions))
        if self._rates:
            rules = solver._rules()
            rows = np.searchsorted(solver.elements, elements)
            for start in range(0, elements.size, _RULE_CHUNK):
                chunk = slice(start, start + _RULE_CHUNK)
                parts, weights = rules.values([values for _, values, _ in self._rates], rows[chunk])
                volume = weights.sum(axis=1)[:, None]
                for (_, gradient), (factor, _, permittivity) in zip(parts, self._rates):
                    density[chunk] -= (factor * permittivity[chunk, None] / volume
                                       * np.einsum('mqc,mq->mc', gradient, weights))
        return density

    def present_values(self, values) -> tuple:
        """(sigma, eps0 eps) (None without the kind) the laws give with their present other inputs at the fields of phi
        `values`; None for both without any field."""
        run = self._step_solve()
        local = run._local(values)
        field = run._field(local, run._times_blocks(local))
        if not field.any():
            return None, None
        sigma, permittivity = self.laws.solved_values(run._clamped(field))
        return sigma, None if permittivity is None else EPS0 * permittivity

    def store(self) -> None:
        """The committed values into the material arrays (float32; before a read of the fields)."""
        if self._stored or (self.sigma is None and self.permittivity is None):
            return
        tiny = float(np.finfo(DTYPE).tiny)
        for laws, values, unit in ((self.laws.conduction, self.sigma, 1.0),
                                   (self.laws.permittivity, self.permittivity, EPS0)):
            if laws is not None:
                laws.store(np.maximum(values / unit, tiny))
        self._stored = True

    # --- snapshots ---------------------------------------------------------------------------
    def state(self, point) -> dict:
        """Host copies of the committed values and the newest history point."""
        def copied(values):
            return None if values is None else values.copy()
        return {'sigma': copied(self.sigma), 'permittivity': copied(self.permittivity),
                'energy_density': copied(self.energy_density),
                'charge': None if point is None else point.charge.copy()}

    def restore(self, state, host):
        """Take over a state(); returns its LawPoint (None without an eps_dc law or a started run)."""
        def checked(name, laws):
            values = state[name]
            if values is None:
                return None
            if laws is None or len(values) != len(laws):
                raise ValueError(f'{self.solver._label()}: the saved state belongs to other field-dependent materials')
            return values.copy()
        permittivity = checked('permittivity', self.laws.permittivity)
        self._set(host, checked('sigma', self.laws.conduction), permittivity)
        self.energy_density = checked('energy_density', self.laws.permittivity)
        self._rates = ()
        self._stored = False
        self.store()
        charge = checked('charge', self.laws.permittivity)
        return None if charge is None else LawPoint(charge, permittivity)


_RULE_CHUNK = 20_000   # elements per post-processing block


class _LawSolve(FieldLawIteration):
    """FieldLawIteration on the reduced system of one step (or the stationary start): the law elements' c K + tau g g^T
    is scattered, reduced like the operators and added to the given matrix; one real factorisation per linear solve."""

    _reversed_limit = math.inf   # a field that falls within the step makes the law flux reverse and vanish: harmless

    def __init__(self, solver, laws):
        super().__init__()
        self.solver = solver
        self.laws = laws
        self.dofs = dofs = solver.dofs
        rows = laws.elements if solver.dimensions == 3 else dofs.element_position[laws.elements]
        self.element_dofs = dofs.element_dofs[rows]
        self._law_dofs = LawDofs(self.element_dofs, dofs.n_dofs)
        shape = () if solver.dimensions == 3 else (solver.axisymmetric, dofs.geometry_order)
        self._blocks, self._measure = unit_blocks(dofs.mesh, laws.elements, dofs.n_local, solver.order,
                                                  solver.dimensions, *shape)
        self._split, self._sum = ReducedSplit(), SlotSum()
        self.start_coefficient = 1.0
        self.current_driven = False
        self.values = None            # phi of the last linear solve
        self._system = None           # (host, matrix, rhs, held values, history load, solve)
        self._ports_settled = True

    def run(self, host, matrix, rhs, held, history, solve, warm, limit) -> dict:
        """The converged last step; `values` its phi. solve(matrix, rhs) -> (reduced solution, port currents settled);
        warm: phi to start from, None: cold; limit: linear solves. FieldNotConverged after them."""
        self._log = active_log()
        self._system = (host, matrix, rhs, held, history, solve)
        self._start = self.start_coefficient
        self.warm = warm is not None
        self.values = warm
        self.solves_left = limit
        count = self.n_iterations
        try:
            step, converged = self._iterate()
        except SolveLimitReached:
            step, converged = self.last_step, False
        finally:
            self._system = None
        if not converged:
            names = ', '.join(law.name for law in self.laws.laws)
            raise FieldNotConverged(
                f'{self._label()}: the Newton solve of the field-dependent {names} did not converge in '
                f'{self.n_iterations - count} linear solves (relative flux error {step["flux_error"]:.2e}, field '
                f'change {step["change"]:.2e}); check that value x |E| rises smoothly with |E| (no jumps)')
        return step

    def solved_field(self, step) -> np.ndarray:
        """Element fields the laws are read at in the solution (0 everywhere without any field)."""
        field = step['field']
        return self._clamped(field) if field.max() > 0.0 else field

    def gathered(self, local) -> np.ndarray:
        """Full-numbering sum of local rows."""
        return scatter_local(self.dofs.n_dofs, self.element_dofs, local)

    # --- FieldLawIteration hooks ----------------------------------------------------
    def _solve_linear(self, coefficient, tau=None, direction=None, load=None) -> None:
        host, matrix, rhs, held, history, solve = self._system
        blocks = coefficient[:, None, None] * self._blocks
        if direction is not None:
            blocks += (tau[:, None] * direction)[:, :, None] * direction[:, None, :]
        local = -np.einsum('mij,mj->mi', blocks, self._local(held))
        if direction is not None:
            local += load[:, None] * direction
        if history is not None:
            local += history
        laws, _ = self._split.split(blocks_csr(self._law_dofs, self._law_dofs.rows, blocks), host.free, host.fixed)
        total = self._sum.sum([matrix, host.reduction.reduce(laws)])
        solution, self._ports_settled = solve(total, rhs + host.reduction.restrict(self.gathered(local)[host.free]))
        values = held.copy()
        values[host.free] = host.reduction.prolong(solution)
        self.values = values

    def _solution(self) -> np.ndarray:
        return self.values

    def _local(self, values) -> np.ndarray:
        return values[self.element_dofs]

    def _linear_quadratic(self, difference, laws_part) -> float:
        host, matrix = self._system[:2]
        reduced = host.reduction.masters(difference[host.free])
        return float(reduced @ (matrix @ reduced))

    def _current_driven(self) -> bool:
        return self.current_driven

    def _settled(self) -> bool:
        return self._ports_settled

    def _tolerance(self) -> float:
        return self.solver.tolerance

    def _change_tolerance(self) -> float:
        return max(CHANGE_TOLERANCE, self.solver.tolerance)

    def _label(self) -> str:
        return self.solver._label()

    def _stream_label(self) -> str:
        return self.solver.name


__all__ = ('CONDUCTIVITY_LAW', 'PERMITTIVITY_LAW', 'LawPoint', 'LawStep', 'TransientFieldLaws')
