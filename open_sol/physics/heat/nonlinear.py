"""The heat solve where a surface loss or a heat source follows the temperature itself: one Newton loop for every mesh
(StateSolveMixin), steady and transient, over StateTerm objects: radiation to the ambient (RadiationLaw) and between
surfaces (ExchangeTerm), convection with h(T) (ConvectionTerm), the heat of a current along a bar (current_heating)."""
# One round: every term is linearised at a temperature point T_k (q ~ q_k + g (T - T_k), g in the matrix as a loss), one
# linear heat problem is solved and T - T_k judged. Two things a diagonal cannot hold are solved with it exactly, not
# lagged: the heat a patch takes from the others, and the current's redistribution over the section. Both read the
# solution through few numbers z (patch temperatures, one number per current) and give heat linear in z, so z = F(z)
# with F affine is solved by GMRES, each F one solve on the kept factor.
#
# The next point is not always the solved T: T^4 linearised at a cold point overshoots (300 K -> 6000 K), and h(T) and
# sigma(T) have a range. Radiation goes to the temperature whose true T^4 is the linearised one (radiated_point), which
# for the whole enclosure keeps the heat of the linear solve; the other laws move by at most POINT_FACTOR.
import math

import numpy as np

from ...core.backend import array_module_of, to_host
from ...core.constants import STEFAN_BOLTZMANN
from ...core.iteration_log import IterationStream, active_log
from .contact_layers import CONTACT_TOLERANCE, contact_stream, contact_unconverged

MAX_SOLVES = 50               # rounds of a steady solve, or of one transient step
STATE_TOLERANCE = 1e-7        # steady: largest |T - T_k| of a term over its largest temperature
ROUNDING_CHANGE = 1e-5        # a loop left at a change below this is at the rounding of its linear solver: a warning
STEP_TOLERANCE = 5e-3         # the same of a transient step: the error of T^4 there is 6 x its square, 1.5e-4
POINT_FACTOR = 1.5            # h(T), sigma(T): most a linearisation point moves per round (factor)
RUNAWAY_TEMPERATURE = 1e4     # K: a loop that grows past this has no steady state (every conductor has boiled)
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


# ---- terms ----
class StateTerm:
    """A loss per area q(T) on a site of the solver (state_sites): `law` has linearise(T) -> (slope, loss), advance(
    point, solved) and reference [K]."""

    radiating = True
    unknowns = 0   # entries of z this term adds
    heats = False  # a source that may grow faster than the cooling

    def __init__(self, site, law):
        self.site, self.law = site, law
        self.point = None                      # T of the linearisation in the system
        self.solved = None                     # T of the last read

    def restart(self) -> None:
        """A new loop: its first point is the present temperature."""
        self.point = None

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
        slope, loss = self.law.linearise(point)
        self.site.write(point, slope, loss)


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
        self.site.add_inflow(self.law.exchange(self.point, z), load)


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
                           'Newton re-linearisation of the radiation, h(T) and the heat of a current, one round each',
                           'largest temperature change where such heat acts / largest temperature',
                           tolerance=STATE_TOLERANCE, solve_label='steady solve')


class StateSolveMixin:
    """The Newton loop over `state_terms`. A solver has _prepare_round(time_step, transient) (assemble what is stale),
    _step_start(), _new_load(), _solve_load(load, start, guess) with load None for none and start the unknown at the
    step start (None: the present values, which are those), _last_solution(), _solve_alone(time_step, transient, start,
    law) -> bool (True: a solve of its own, phase change or coupled surface law, was done instead), starts_steady,
    _update_contacts(keep_settled, accelerate), _interface, _checked_surface_law(transient) and `radiating_places`."""

    radiating_places = 'cells'

    def _init_state_terms(self) -> None:
        self.state_terms = []
        self.face_terms = {}            # outer face -> the convection term there (a later condition replaces it)
        self.state_solves = 0           # rounds beyond the first of a solve (work counter)
        self.state_linear_solves = 0    # linear solves of every round (work counter)
        self.contact_iterations = 0     # steady R(T) rounds of the contact layers solved (work counter)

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

    def _read_terms(self) -> tuple:
        """(change, coldest radiating T, hottest T) over the terms."""
        change, coldest, hottest = 0.0, math.inf, 0.0
        for term in self.state_terms:
            moved, low, high = term.read()
            if not (math.isfinite(low) and math.isfinite(high)):
                raise RuntimeError(f"heat '{self.name}': the temperature is not finite where its heat follows it")
            change, hottest = max(change, moved), max(hottest, high)
            if term.radiating:
                coldest = min(coldest, low)
        return change, coldest, hottest

    def _solve_rounds(self, time, time_step, transient, contact_loop) -> None:
        """Steady: rounds until no term's temperature changes by more than STATE_TOLERANCE (and the contact layers and
        a coupled surface law have settled), else RuntimeError. Transient: every round solves the step from its start;
        the first, linearised at the start with the exchange of the start, is the step when the temperatures change by
        at most STEP_TOLERANCE in it. The last linearisation is not written again: the system stays the solved one."""
        law = self._checked_surface_law(transient)
        looping = bool(self.state_terms) or contact_loop or law is not None
        for term in self.state_terms:
            term.restart()
        tolerance = STEP_TOLERANCE if transient else STATE_TOLERANCE
        log = active_log() if looping and not transient else None
        start, growth = None, 0.0
        for solves in range(MAX_SOLVES + 1):
            change = contact_change = law_change = 0.0
            if contact_loop:
                contact_change = self._update_contacts(keep_settled=solves > 0, accelerate=True)
                if log is not None and solves:
                    log.add(contact_stream(self.name), solves, contact_change)
            if self.state_terms:
                change, coldest, hottest = self._read_terms()
                if log is not None and solves:
                    log.add(state_stream(self.name), solves, change)
            if law is not None:
                law_change = self._linearise_surface_law(law, solves, log, change, contact_change)
            if solves:
                settled = (change <= tolerance and contact_change <= CONTACT_TOLERANCE
                           and law_change <= STATE_TOLERANCE)
                if settled or not looping:
                    if self.state_terms:
                        check_radiating_temperature(self.name, coldest, self.radiating_places)
                        if transient and hottest > RUNAWAY_TEMPERATURE and any(term.heats for term in self.state_terms):
                            raise RuntimeError(self._runaway_text(time, transient))
                    return
                if self.state_terms and growth >= 1.0 and hottest > RUNAWAY_TEMPERATURE:
                    raise RuntimeError(self._runaway_text(time, transient))
                if solves == MAX_SOLVES:
                    self._report_unsettled(time, transient, tolerance, change, contact_change, law, law_change, growth)
                    return
                self.state_solves += int(bool(self.state_terms))
                self.contact_iterations += int(contact_loop)
            for term in self.state_terms:
                term.linearise()
            self._prepare_round(time_step, transient)
            if transient and looping and start is None:
                start = self._step_start()
            if self._solve_alone(time_step, transient, start, law):
                continue
            growth = self._solve_coupled(start, lagged=transient and solves == 0)

    def _solve_coupled(self, start, lagged) -> float:
        """The linearised problem with the terms' z (module header) by GMRES on z = F(z); lagged: z = 0, the exchange
        of the linearisation point. Returns the growth of the terms that heat: the largest eigenvalue of F, >= 1 where
        the heat grows faster with the temperature than the cooling (then z = 0 is solved: the temperature rises and the
        next round judges the cooling there)."""
        terms = [term for term in self.state_terms if term.unknowns]
        self._solve_load(None, start, None)
        self.state_linear_solves += 1
        if lagged or not terms:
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
        norm = float(np.linalg.norm(offset))
        root = math.sqrt(offset.size)
        temperature = max(float(np.max(np.abs(to_host(term.point)))) for term in terms)
        limit = max(KRYLOV_TOLERANCE * norm, _KRYLOV_FLOOR * temperature * root)
        heats = any(term.heats for term in terms)
        if norm <= limit and not heats:
            return 0.0
        probe = max(norm, root)   # F is affine: differences of ~1 K rms stand above the rounding of the solves
        basis = [offset / norm] if norm > 0.0 else [np.full(offset.size, 1.0 / root)]
        hessenberg = np.zeros((KRYLOV_STEPS + 1, KRYLOV_STEPS))
        count = min(KRYLOV_STEPS, offset.size)
        for step in range(count):
            solve(probe * basis[step])
            image = (response() - offset) / probe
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
        if growth >= 1.0:
            self._solve_load(None, start, first)
            self.state_linear_solves += 1
        else:
            solve(np.array(basis[:size]).T @ weights)
        return growth

    # ---- a loop that does not settle ----
    def _report_unsettled(self, time, transient, tolerance, change, contact_change, law, law_change, growth) -> None:
        """RuntimeError of a loop of state_terms after MAX_SOLVES rounds (a warning where the rest is the rounding of
        the linear solver); the contact layers and a coupled surface law report as their own rules say."""
        if self.state_terms and not change <= tolerance:
            check_radiating_temperature(self.name, self._read_terms()[1], self.radiating_places)
            if growth >= 1.0:
                raise RuntimeError(self._runaway_text(time, transient))
            where = (f'the step to t = {time:.6g} s' if transient else
                     'the steady state the run starts from (initial_state)' if self.starts_steady else
                     'the steady state')
            if change > ROUNDING_CHANGE:
                raise RuntimeError(
                    f"heat '{self.name}': {where} was not found: in the last of {MAX_SOLVES} rounds the temperature "
                    f'still changed by {change:.3g} (relative, wanted {tolerance:g}) where the heat follows it '
                    '(radiation, h of T, the heat of a current). '
                    + ('Shorten time_step' if transient else
                       'Start from a T0 near the expected temperature, check an h or sigma_dc expression for jumps, or '
                       + ('start from given temperatures (initial_state initial_values)' if self.starts_steady else
                          'run to the steady state in time (time_mode transient)')))
            self.runtime_warnings.append(
                f"heat '{self.name}': the temperature where the heat follows it still changes by {change:.3g} "
                f'(relative) after {MAX_SOLVES} rounds, wanted {tolerance:g}: the rounding of the linear solver. Use '
                'double precision for the last digits')
        if not contact_change <= CONTACT_TOLERANCE:
            self.runtime_warnings.append(contact_unconverged(self.name, MAX_SOLVES, self._interface))
        if law is not None and not law_change <= STATE_TOLERANCE:
            self._surface_law_unsettled(law, law_change)

    def _runaway_text(self, time, transient) -> str:
        names = '; '.join(term.label for term in self.state_terms if term.heats)
        return (f'{names}: thermal runaway, '
                + (f'the temperature passes {RUNAWAY_TEMPERATURE:g} K in the step to t = {time:.6g} s' if transient else
                   'there is no steady state' + (' to start from (initial_state)' if self.starts_steady else ''))
                + ': the heat of the current grows faster with the temperature than the cooling, because the '
                'resistance rises. Lower the current, enlarge the section or improve the cooling'
                + ('; a shorter duration shows the rise' if transient else
                   '. From given temperatures (initial_state initial_values) the run shows how fast it heats up'
                   if self.starts_steady else
                   '. A transient run (time_mode transient) shows how fast it heats up'))

    # ---- hooks with a default ----
    def _checked_surface_law(self, transient):
        """The coupled surface law of this step (element meshes)."""

    def _clear_state_records(self) -> None:
        """A reused build: each value warns of its own range."""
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
