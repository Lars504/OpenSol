"""The heat solve where a surface loss or a heat source follows the temperature itself: one Newton loop for every mesh
(StateSolveMixin), steady and transient, over StateTerm objects: radiation to the ambient (RadiationLaw) and between
surfaces (ExchangeTerm), convection with h(T) (ConvectionTerm), the heat of a current along a bar (current_heating), a
contact resistance R(T) (contact_layers.ContactTerm), heat that a coupled physics takes (surface_law.SurfaceLawTerm)."""
# One round: every term is linearised at a temperature point T_k (q ~ q_k + g (T - T_k), g in the matrix as a loss), one
# linear heat problem is solved and T - T_k judged. What a diagonal cannot hold is solved with it exactly, not lagged:
# the heat a patch takes from the others, the current's redistribution over the section, the change of a contact
# resistance. Each reads the solution through numbers z (patch temperatures, one number per current or contact face) and
# gives heat linear in z, so z = F(z) with F affine is solved by GMRES, each F one solve on the kept factor.
#
# The next point is not always the solved T: T^4 linearised at a cold point overshoots (300 K -> 6000 K), and h(T) and
# sigma(T) have a range. Radiation goes to the temperature whose true T^4 is the linearised one (radiated_point), which
# for the whole enclosure keeps the heat of the linear solve, a contact layer does the same with its flux; the other
# laws move by at most POINT_FACTOR.
#
# A transient step is one round where that is exact enough. The error of a round must be of second order in the step's
# temperature change: what is left out of the tangent (an exchange taken from the step start, say) is an error of the
# first order, which adds up over the steps to more than that of implicit Euler, the worse the shorter the steps look.
# So the exchange z is solved in every round, and a step is accepted by the heat that its linearisation misses of the
# laws at the solved temperature, not by the temperature change alone: some tangents are not complete (a falling loss, a
# conductivity that rises with T).
import math

import numpy as np

from ...core.backend import array_module_of, to_host
from ...core.constants import STEFAN_BOLTZMANN
from ...core.iteration_log import IterationStream, active_log

MAX_SOLVES = 50               # rounds of a steady solve, or of one transient step
STATE_TOLERANCE = 1e-7        # steady: largest |T - T_k| of a term over its largest temperature
ROUNDING_CHANGE = 1e-5        # a loop left at a change below this (or the residual where the linear solver stalled) is
#                               at the rounding of its linear solver: a warning
STALLED_ROUNDS = 10           # ... and ends after so many rounds that did not halve the change
WORST_ROUNDING = 1e-3         # the largest change that may pass as rounding, whatever the residual
STEP_TOLERANCE = 5e-3         # the same of a transient step, and ...
MISSED_SHARE = 0.02           # ... the heat a round misses of the laws, as a share of its change in the step: implicit
#                               Euler itself is off by half that change. T^4 stays below it at STEP_TOLERANCE
STEP_ROUNDS = 6               # rounds after which the temperature alone decides: an h or a sigma that jumps within the
#                               step has no tangent there
POINT_FACTOR = 1.5            # h(T), sigma(T): most a linearisation point moves per round (factor)
UNSETTLED_SOLVES = 10          # steady solves in a row that find no state: a coupling loop around them does not help
RUNAWAY_TEMPERATURE = 1e4     # K: a loop that grows past this has no steady state (every conductor has boiled)
RUNAWAY_GROWTH = 0.99         # largest eigenvalue of F (_solve_coupled) there: a resistance ~ T ends just below 1
KRYLOV_STEPS = 40
KRYLOV_TOLERANCE = 1e-3       # of the GMRES on z relative to its first residual (Newton squares the rest away)
_KRYLOV_FLOOR = 1e-8          # ... and relative to the temperature
_DIFFERENCE = 1e-5            # relative step of the central differences of h(T) and sigma(T)


# ---- rules of the radiation ----
def check_radiation(name, emissivity, ambient_temperature) -> None:
    """ValueError unless 0 <= emissivity <= 1 and T_amb > 0 K."""
    if not (0.0 <= emissivity <= 1.0 and ambient_temperature > 0.0):
        raise ValueError(f"heat '{name}': radiation needs 0 <= emissivity <= 1 and T_amb > 0 K, got "
                         f'{emissivity}, {ambient_temperature}')


def check_radiating_temperature(name, coldest, radiating) -> None:
    """RuntimeError when a solved temperature on radiating cells / boundaries is <= 0 K or NaN."""
    if not coldest > 0.0:
        raise RuntimeError(f"heat '{name}': the temperature on radiating {radiating} reached {coldest:.4g} K, but "
                           'radiation eps sigma (T^4 - T_amb^4) needs T > 0 K: a heat sink larger than conduction and '
                           'radiation can supply, or a transient time_step too long for the cooling')


def radiated_point(point, solved):
    """The next linearisation point of a T^4 law after a solve linearised at `point` gave `solved`: where the
    temperature rose, the one whose T^4 is the linearised value point^4 + 4 point^3 (solved - point); where it fell, the
    solved one (Newton comes from above without overshoot), at least half the point."""
    xp = array_module_of(solved)
    rise = xp.maximum(solved - point, 0.0)
    return xp.where(solved > point, (point ** 3 * (point + 4.0 * rise)) ** 0.25, xp.maximum(solved, 0.5 * point))


def bounded_point(point, solved):
    """The solved temperature, at most POINT_FACTOR away from the last point."""
    return array_module_of(solved).clip(solved, point / POINT_FACTOR, point * POINT_FACTOR)


def slope_of(function, temperature):
    """d function / dT by central differences (the laws are smooth formulas or expressions, in float64)."""
    step = _DIFFERENCE * temperature
    return (function(temperature + step) - function(temperature - step)) / (2.0 * step)


class RadiationLaw:
    """Heat c (T^4 - T_amb^4) per area to the ambient, c = eps sigma."""

    def __init__(self, emissivity, ambient_temperature):
        self.coefficient = float(emissivity) * STEFAN_BOLTZMANN
        self.reference = float(ambient_temperature)   # a temperature of the law: scale of its relative change

    def linearise(self, temperature) -> tuple:
        cube = temperature * temperature * temperature
        return 4.0 * self.coefficient * cube, self.coefficient * (cube * temperature - self.reference ** 4)

    advance = staticmethod(radiated_point)


def largest_share(part, whole) -> float:
    """max |part| / max |whole|, 0 for a part of 0."""
    xp = array_module_of(part)
    part, whole = (float(value) for value in to_host(xp.stack((xp.max(xp.abs(part)), xp.max(xp.abs(whole))))))
    return part / max(whole, 1e-300)


# ---- terms ----
class StateTerm:
    """A loss per area q(T) on a site of the solver (state_sites): `law` has linearise(T) -> (slope, loss), advance(
    point, solved) and reference [K]."""

    radiating = True
    unknowns = 0   # entries of z this term adds
    heats = False  # a source (or a resistance) that may grow faster than the cooling: with `label` and `runaway`, why
    subject = 'where the heat follows it (radiation, h of T, the heat of a current)'   # of an unsettled temperature
    advice = 'check an h or sigma_dc expression for jumps'

    def __init__(self, site, law):
        self.site, self.law = site, law
        self.point = None                      # T of the linearisation in the system
        self.solved = None                     # T of the last read
        self._linear = None                    # (slope, loss) at the point
        self._started = None                   # (loss, T) at the first point of the loop
        self._inflow = 0.0                     # heat per area from the others in the last solve

    def restart(self) -> None:
        """A new loop: its first point is the present temperature."""
        self.point = self._started = None

    def read(self) -> tuple:
        """(largest |T - point| over the largest temperature, inf without a point; coldest, hottest T) now."""
        solved = self.solved = self.site.temperature()
        xp = array_module_of(solved)
        moved = xp.zeros(()) if self.point is None else xp.max(xp.abs(solved - self.point))
        low, high, moved = (float(value) for value in to_host(xp.stack((xp.min(solved), xp.max(solved), moved))))
        change = math.inf if self.point is None else moved / max(high, self.law.reference)
        return change, low, high

    def linearise(self) -> None:
        """Write the law into the system at the next point."""
        self.point = self.solved if self.point is None else self.law.advance(self.point, self.solved)
        self._write(self.point)

    def _write(self, point) -> None:
        slope, loss = self._linear = self.law.linearise(point)
        if self._started is None:
            self._started = loss, point
        self._inflow = 0.0
        self.site.write(point, slope, loss)

    def missed(self) -> float:
        """The heat that the last solve misses of the law at the temperatures it gave (the last read), as a share of
        the change of that heat since the loop began, or of what the change of T alone makes of it where that is more
        (two surfaces that warm up together): the largest of each over the site."""
        slope, loss = self._linear
        first, start = self._started
        actual = self.law.linearise(self.solved)[1]
        return largest_share(actual - (loss + slope * (self.solved - self.point) - self._inflow),
                             abs(actual - first) + abs(slope * (self.solved - start)))

    def settle(self) -> None:
        """The last read is the solution."""

    def failure(self) -> str:
        """Why a loop without a solution has none, '' where the term cannot tell."""
        return ''


class ExchangeTerm(StateTerm):
    """Radiation between the patches of an enclosure (surface_radiation.Enclosure as the law): the loss of a patch by
    its own temperature in the matrix, the heat from the others through z = T - T_k per patch."""

    def __init__(self, site, enclosure):
        super().__init__(site, enclosure)
        self.unknowns = enclosure.patches.count

    def response(self) -> np.ndarray:
        """z of the last solve, host [K]."""
        return self.site.temperature() - self.point

    def add_inflow(self, z, load) -> None:
        self._inflow = self.law.exchange(self.point, z)
        self.site.add_inflow(self._inflow, load)


class ConvectionTerm(StateTerm):
    """Convection q = h(T) (T - T_ext) (air_convection.ConvectionLaw)."""

    radiating = False

    def coefficients(self) -> tuple:
        """Host (h, areas) at the last temperatures."""
        temperature = self.solved if self.solved is not None else self.site.temperature()
        return (np.asarray(to_host(self.law.coefficient(temperature)), dtype=np.float64),
                np.asarray(to_host(self.site.area), dtype=np.float64))


# ---- the loop ----
def state_stream(name) -> IterationStream:
    """core.iteration_log stream of the Newton rounds of heat physics `name`."""
    return IterationStream(f'{name}/temperature_laws', name, 'settling the heat that follows the temperature',
                           'Newton re-linearisation of the radiation, h(T), the heat of a current, contact resistances '
                           'and coupled surfaces, one round each',
                           'largest temperature change where such heat acts / largest temperature',
                           tolerance=STATE_TOLERANCE, solve_label='steady solve')


class StateSolveMixin:
    """The Newton loop over `state_terms`, and those of _further_terms(transient). A solver has
    _prepare_round(time_step, transient) (assemble what is stale), _step_start(), _new_load(), _solve_load(load, start,
    guess) with load None for none and start the unknown at the step start (None: the present values, which are those),
    _last_solution(), _solve_alone(time_step, transient, start) -> bool (True: a solve of its own, phase change, was
    done instead), starts_steady, _further_terms(transient) and `radiating_places`."""

    radiating_places = 'cells'
    # solver_hooks.SettlingSolver: a coupling loop solves again with newer fields, so a steady state that was not found
    # is told by check_settled() after the loop
    solved_again = False
    _unsettled = ''         # what check_settled has to say of the last steady solve ...
    _only_rounding = False  # ... as a warning
    _unsettled_solves = 0   # ... one after the other

    def check_settled(self) -> None:
        """RuntimeError where the last steady solve did not find its state; a run warning where the rest is rounding."""
        text, self._unsettled = self._unsettled, ''
        if text and not self._only_rounding:
            raise RuntimeError(text)
        if text:
            self.runtime_warnings.append(text)

    def _init_state_terms(self) -> None:
        self.state_terms = []
        self.face_terms = {}            # outer face -> the convection term there (a later condition replaces it)
        self.state_solves = 0           # rounds beyond the first of a solve (work counter)
        self.state_linear_solves = 0    # linear solves of every round (work counter)

    def add_state_term(self, term) -> None:
        """Register a term and linearise it at the present temperature (its loss may be the only anchor)."""
        self.state_terms.append(term)
        term.read()
        term.linearise()

    def _drop_face_term(self, face) -> None:
        term = self.face_terms.pop(face, None)
        if term is not None:
            term.site.clear()
            self.state_terms.remove(term)

    def _read_terms(self, terms, time, transient) -> tuple:
        """(change, coldest radiating T, hottest T, the term that changes most) over `terms`."""
        change, coldest, hottest, worst = 0.0, math.inf, 0.0, None
        for term in terms:
            moved, low, high = term.read()
            if not (math.isfinite(low) and math.isfinite(high)):
                raise RuntimeError(self._runaway_text(time, transient) if any(other.heats for other in terms) else
                                   f"heat '{self.name}': the temperature is not finite where its heat follows it")
            if worst is None or moved > change:
                change, worst = moved, term
            hottest = max(hottest, high)
            if term.radiating:
                coldest = min(coldest, low)
        return change, coldest, hottest, worst

    def _solve_rounds(self, time, time_step, transient) -> None:
        """Steady: rounds until no term's temperature changes by more than STATE_TOLERANCE, else RuntimeError
        (check_settled where the solve is repeated). Transient: every round solves the step from its start; the first,
        linearised at the start, is the step when _step_settled. The last linearisation is not written again: the system stays the solved one."""
        terms = self.state_terms + self._further_terms(transient)
        self._unsettled = ''
        for term in terms:
            term.restart()
        tolerance = STEP_TOLERANCE if transient else STATE_TOLERANCE
        log = active_log() if terms and not transient else None
        start, growth = None, 0.0
        smallest, stalled = math.inf, 0
        for solves in range(MAX_SOLVES + 1):
            change, coldest, hottest, worst = self._read_terms(terms, time, transient)
            if log is not None and solves:
                log.add(state_stream(self.name), solves, change)
            if solves:
                runaway = hottest > RUNAWAY_TEMPERATURE and any(term.heats for term in terms)
                if change <= tolerance and (not transient or self._step_settled(terms, change, solves)):
                    check_radiating_temperature(self.name, coldest, self.radiating_places)
                    if transient and runaway:
                        raise RuntimeError(self._runaway_text(time, transient))
                    for term in terms:
                        term.settle()
                    self._unsettled_solves = 0
                    return
                if runaway and growth >= RUNAWAY_GROWTH:
                    raise RuntimeError(self._runaway_text(time, transient))
                smallest, stalled = (change, 0) if change <= 0.5 * smallest else (smallest, stalled + 1)
                rounding = change <= self._rounding()
                if solves == MAX_SOLVES or stalled >= STALLED_ROUNDS and rounding:
                    self._report_unsettled(time, transient, tolerance, change, coldest, worst, growth, solves, rounding)
                    for term in terms:
                        term.settle()
                    return
                self.state_solves += 1
            for term in terms:
                term.linearise()
            self._prepare_round(time_step, transient)
            if transient and terms and start is None:
                start = self._step_start()
            if self._solve_alone(time_step, transient, start):
                continue
            growth = self._solve_coupled(terms, start)

    @staticmethod
    def _step_settled(terms, change, solves) -> bool:
        """Whether a round of a transient step that changes the temperatures by `change` <= STEP_TOLERANCE carries the
        heat of the laws (MISSED_SHARE); without looking where the change is at the rounding of T."""
        return (change <= ROUNDING_CHANGE or solves >= STEP_ROUNDS
                or all(term.missed() <= MISSED_SHARE for term in terms))

    def _solve_coupled(self, terms, start) -> float:
        """The linearised problem with the terms' z (module header) by GMRES on z = F(z). Returns the growth of the terms that heat: the largest eigenvalue of F, >= 1 where
        the heat grows faster with the temperature than the cooling (then z = 0 is solved: the temperature rises and the
        next round judges the cooling there)."""
        terms = [term for term in terms if term.unknowns]
        self._solve_load(None, start, None)
        self.state_linear_solves += 1
        if not terms:
            return 0.0
        bounds = np.cumsum([0] + [term.unknowns for term in terms])

        def response():
            return np.concatenate([term.response() for term in terms])

        def solve(z):
            load = self._new_load()
            for term, low, high in zip(terms, bounds[:-1], bounds[1:]):
                term.add_inflow(z[low:high], load)
            self._solve_load(load, start, first)
            self.state_linear_solves += 1

        first = self._last_solution()
        offset = response()
        heats = any(term.heats for term in terms)
        if not np.isfinite(offset).all():   # the next read tells
            return math.inf if heats else 0.0
        norm = float(np.linalg.norm(offset))
        root = math.sqrt(offset.size)
        temperature = max(float(np.max(np.abs(to_host(term.point)))) for term in terms)
        limit = max(KRYLOV_TOLERANCE * norm, _KRYLOV_FLOOR * temperature * root)
        if norm <= limit and not heats:
            return 0.0
        probe = max(norm, root)   # F is affine: differences of ~1 K rms stand above the rounding of the solves
        basis = [offset / norm] if norm > 0.0 else [np.full(offset.size, 1.0 / root)]
        hessenberg = np.zeros((KRYLOV_STEPS + 1, KRYLOV_STEPS))
        count = min(KRYLOV_STEPS, offset.size)
        for step in range(count):
            solve(probe * basis[step])
            image = (response() - offset) / probe
            if not np.isfinite(image).all():
                solve(np.zeros(offset.size))
                return math.inf if heats else 0.0
            for _ in range(2):   # Gram-Schmidt, twice
                for row, vector in enumerate(basis):
                    share = float(vector @ image)
                    hessenberg[row, step] += share
                    image = image - share * vector
            rest = hessenberg[step + 1, step] = float(np.linalg.norm(image))
            size = step + 1
            shifted = np.eye(size + 1, size) - hessenberg[:size + 1, :size]
            target = np.zeros(size + 1)
            target[0] = norm
            weights = np.linalg.lstsq(shifted, target, rcond=None)[0]
            if (np.linalg.norm(shifted @ weights - target) <= limit or size == count
                    or rest <= 1e-12 * float(np.linalg.norm(hessenberg[:size, step]))):
                break
            basis.append(image / rest)
        growth = float(np.max(np.linalg.eigvals(hessenberg[:size, :size]).real)) if heats else 0.0
        solve(np.zeros(offset.size) if growth >= 1.0 else np.array(basis[:size]).T @ weights)
        return growth

    # ---- a loop that does not settle ----
    def _rounding(self) -> float:
        """Relative change of a temperature that the last linear solve cannot tell from none."""
        residual = self.system.linear_solver.last_residual   # nan unless it stalled: not taken
        return min(max(ROUNDING_CHANGE, residual), WORST_ROUNDING)

    def _report_unsettled(self, time, transient, tolerance, change, coldest, worst, growth, solves, rounding) -> None:
        """A loop that ends while it still moves `worst`: check_settled, later where the solve is repeated."""
        check_radiating_temperature(self.name, coldest, self.radiating_places)
        if growth >= 1.0:
            raise RuntimeError(self._runaway_text(time, transient))
        where = (f'the step to t = {time:.6g} s' if transient else
                 'the steady state the run starts from (initial_state)' if self.starts_steady else 'the steady state')
        text = f"heat '{self.name}': {where} was not found: "
        reason = worst.failure()
        if rounding:
            text = (f"heat '{self.name}': the temperature {worst.subject} still changes by {change:.3g} (relative) "
                    f'after {solves} rounds, wanted {tolerance:g}: the rounding of the linear solver. Use double '
                    'precision for the last digits')
        elif reason:
            text += reason
        else:
            text += (f'in the last of {MAX_SOLVES} rounds the temperature still changed by {change:.3g} (relative, '
                     f'wanted {tolerance:g}) {worst.subject}. '
                     + ('Shorten time_step' if transient else
                        f'Start from a T0 near the expected temperature, {worst.advice}, or '
                        + ('start from given temperatures (initial_state initial_values)' if self.starts_steady else
                           'run to the steady state in time (time_mode transient)')))
        self._unsettled, self._only_rounding = text, rounding
        self._unsettled_solves = 0 if rounding else self._unsettled_solves + 1
        if transient or not self.solved_again or self._unsettled_solves >= UNSETTLED_SOLVES:
            self.check_settled()

    def _runaway_text(self, time, transient) -> str:
        heating = [term for term in self.state_terms + self._further_terms(transient) if term.heats]
        names = '; '.join(term.label for term in heating)
        return (f'{names}: thermal runaway, '
                + (f'the temperature passes {RUNAWAY_TEMPERATURE:g} K in the step to t = {time:.6g} s' if transient else
                   'there is no steady state' + (' to start from (initial_state)' if self.starts_steady else ''))
                + ': ' + '. '.join(dict.fromkeys(term.runaway for term in heating))
                + ('; a shorter duration shows the rise' if transient else
                   '. From given temperatures (initial_state initial_values) the run shows how fast it heats up'
                   if self.starts_steady else
                   '. A transient run (time_mode transient) shows how fast it heats up'))

    # ---- hooks with a default ----
    def _further_terms(self, transient) -> list:
        """Terms that are not registered: contact layers with R(T), in steady solves a coupled surface law."""
        return []

    def _clear_state_records(self) -> None:
        """A reused build: each value warns of its own range and settles for itself."""
        self._unsettled, self._unsettled_solves = '', 0
        for term in self.state_terms:
            if isinstance(term, ConvectionTerm):
                term.law.warned = False

    def _check_ranges(self) -> None:
        """A run warning, once per law, for a convection formula outside its range."""
        for term in self.state_terms:
            if isinstance(term, ConvectionTerm):
                text = term.law.range_problem(term.solved)
                if text:
                    self.runtime_warnings.append(text)
