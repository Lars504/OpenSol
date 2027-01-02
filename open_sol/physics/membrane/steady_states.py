"""Nonlinear steady states of a driven membrane that stretches (nonlinear_vibration study): every state over the drive
level or the frequency, stable or not, without time stepping. solve_steady_states(system, stretching, options, peak_of,
checkpoint, label) -> SteadyStates (the states with their free-dof solutions). Study side: steady_state_report.py."""
# T(omega) W + F1(W) = s f (stretching.py, one harmonic). The curve is not followed on the mesh: the states of one drive
# lie close to a small space (harmonic_reduction.py), so
# 1. one factor of T at the drive frequency (middle of the band); the basis starts with the linear response and the
#    resonances nearest the drive (shift-invert Arnoldi on that factor), as many as the stretching can bring into play:
#    beyond twice the largest frequency shift of the states;
# 2. the curve is followed on the basis (solution_curves.py: a dense system of some 20 unknowns per step), its states put
#    into the full equation on the mesh, and d = T^-1 (residual) added to the basis where it is not small; again until
#    every reported state passes. Two measures, both <= tolerance: |d| / |W|, and |d . r| / |s f . W|, the error of the
#    slow equation of the resonance relative to the drive term: a frequency error counts against the linewidth, whatever
#    the Q;
# 3. the least damped disturbance of a few states is put into the full linearised equation the same way.
# Costs one complex factor per frequency band, the in-plane factor, one in-plane solve per pair of shapes (m (m + 1) / 2)
# and four solves per reported state. The third harmonic of w is left out; its size is estimated for the largest state
# from the force 1/2 N2 grad W at 3 omega with one more factor.
import math
import time
from dataclasses import dataclass, field

import numpy as np

from ...solvers.block_krylov import UnfinishedSearch, general_pairs
from .biased_vibration import BiasedForce, BiasedOperator, BiasedReduction
from .harmonic_reduction import DrivenOperator, HarmonicReduction
from .solution_curves import CurveError, CurveFollower, complex_state, distance, real_state, slow_rates
from .stretching import INERTIA_CONSEQUENCE, INERTIA_WARN, inertia_text

DRIVE, FREQUENCY = 'drive', 'frequency'
_FIRST_MODES, _MOST_MODES = 6, 48
_MODE_TOLERANCE = 1e-8          # of the shapes that seed the basis
_SHAPE_TOLERANCE = 1e-5         # imaginary part of a resonance kept as a shape of its own
_MOST_SHAPES = 60
_MOST_ROUNDS = 12
_PROBE_STATES = 6               # states per curve put into the full equation before the reported ones
_CONTACT = 0.8                 # of a gap: swing at which a curve of states ends
_START_SHIFT = 1e-4             # the curve starts where stretching changes the linear response by this
_BAND_MARGIN = 0.1              # of the frequency range on each side: a step beyond the end is still interpolated
_NO_LOSS = 1e-13                # decay rate / omega below which the film counts as lossless
_RATE_STATES = 4                # states whose least damped disturbance is checked on the mesh
_RATE_TOLERANCE = 1e-2
_SEARCH_LEVELS = 5              # levels of a curve run at which states apart from it are looked for
THIRD_HARMONIC_LIMIT = 0.05     # |W3| / |W| above which the one-harmonic answer is doubtful


@dataclass(eq=False)
class SteadyState:
    """One state: load factor, angular frequency and its detuning from the reference (0 in a drive sweep),
    coordinates on the basis, curve and branch number (1-based), fold (+1 / -1 / 0), the least damped rate [1/s] (complex), the errors of the full equation and the energy [J] of the cycle
    average (options `images`: per free dof, the drawn part x this = the whole film)."""
    drive: float
    omega: float
    detuning: float
    coordinates: np.ndarray
    curve: int
    branch: int
    fold: int = 0
    rate: complex = 0.0
    field_error: float = math.nan
    drive_error: float = math.nan
    energy: float = math.nan
    stretching_loss: float = 0.0    # power [W] lost by the stretching of the drawn film

    @property
    def stable(self) -> bool:
        return self.fold == 0 and self.rate.real < 0.0


@dataclass(eq=False)
class SteadyStates:
    """Result of a run: states in order of curve and path, `solutions` their free-dof values (system units, one column
    each), folds of every curve [(curve, SteadyState)], counters and texts."""
    parameter: str
    states: list = field(default_factory=list)
    solutions: object = None
    crossings: list = field(default_factory=list)     # [(curve, parameter)]
    pulsings: list = field(default_factory=list)
    n_curves: int = 0
    rest_rate: complex = 0.0      # least damped rate [1/s] of the film at rest, at the reference frequency
    beyond: list = field(default_factory=list)   # drive: folds of the curve from rest above `high` [(fold, parameter)],
                                                 # in path order, from the basis alone (not checked on the mesh)
    third_harmonic: float = math.nan
    info: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    neglected: dict = field(default_factory=dict)   # about a rest shape: _BiasedRun.judge


class _Run:
    """One solve (module header). options: parameter, frequency / drive (the fixed one), low, high (range), levels (list or
    None: a curve of n_points), follow_beyond, largest_amplitude [m], tolerance, max_steps, search_isolated,
    third_harmonic, smallest_drive (the smallest level of interest), drive_scale (DrivenOperator, None), images
    (SteadyState.energy, None)."""

    most_modes = _MOST_MODES

    def __init__(self, system, stretching, options, peak_of, checkpoint, label):
        self.system, self.stretching = system, stretching
        self.options, self.peak_of, self.checkpoint, self.label = options, peak_of, checkpoint, label
        self.over_drive = options['parameter'] == DRIVE
        self.tolerance = options['tolerance']
        self.counts = {'solves': 0, 'factorizations': 0, 'rounds': 0}
        if self.over_drive:
            self.omega = options['omega']
            self.operator = self._operator(self.omega)
        else:
            margin = _BAND_MARGIN * (options['high'] - options['low'])
            self.omega = 0.5 * (options['low'] + options['high'])
            self.operator = self._operator(options['low'] - margin, options['high'] + margin,
                                           drive_scale=options.get('drive_scale'))
        self.reduction = self._reduction()

    def _operator(self, *band, **options) -> DrivenOperator:
        return DrivenOperator(self.system, *band, **options)

    def _reduction(self) -> HarmonicReduction:
        return HarmonicReduction(self.operator, self.stretching)

    def parameter(self, value) -> float:
        """What the curves run over (solution_curves.py) at a drive level or angular frequency."""
        return value if self.over_drive else value - self.operator.reference

    def _range(self) -> tuple:
        return self.parameter(self.options['low']), self.parameter(self.options['high'])

    # ---- solves on the mesh ----
    def factorize(self) -> np.ndarray:
        """Factor of T at the reference frequency; the linear response of the free dofs."""
        self.system.solve(self.omega)
        self.counts['factorizations'] += 1
        self.counts['solves'] += 1
        return np.array(self.system.solution[self.operator.free])

    def solve(self, loads) -> np.ndarray:
        """T^-1 of free-dof columns on the factor at hand."""
        loads = np.asarray(loads, dtype=np.complex128).reshape(self.operator.free.size, -1)
        block = np.zeros((self.system.pencil.shape[0], loads.shape[1]), dtype=np.complex128)
        block[self.operator.free] = loads
        self.counts['solves'] += loads.shape[1]
        return self.system.solve_loads(block)[self.operator.free]

    def first_harmonic(self, vector, omega=None) -> tuple:
        """(F1, <U4>, (N0, N2)) of a state; the force does not depend on omega."""
        xp = self.stretching.xp
        force, energy, tensions = self.stretching.first_harmonic(xp.asarray(vector))
        return np.asarray(force.get() if hasattr(force, 'get') else force), float(energy), tensions

    # ---- the basis ----
    def resonances(self, count) -> None:
        """The `count` resonances nearest the reference frequency (port terms frozen there), their complex frequencies in
        `self.modes`; their shapes join the basis."""
        size, mass = self.operator.free.size, self.operator.mass
        count = min(count, size - 2)
        start = np.random.default_rng(0).standard_normal(size)
        try:
            values, vectors = general_pairs(lambda rows: self.solve(mass @ rows), size, count, start, _MODE_TOLERANCE)
        except UnfinishedSearch as exc:
            raise ValueError(f'{self.label}: the resonances near the drive did not converge ({exc})') from None
        kept = np.abs(values) > 1e-300
        self.modes = np.sqrt(self.omega ** 2 + 1.0 / values[kept])
        if not self.over_drive and not self.counts['rounds']:   # the curves are finest at the resonance: detune from it
            nearest = float(self.modes[np.argmin(np.abs(self.modes - self.omega))].real)
            self.operator.reference = min(max(nearest, self.options['low']), self.options['high'])
            self.reduction.project()
        vectors = vectors[:, kept]
        peaks = vectors[np.argmax(np.abs(vectors), axis=0), np.arange(vectors.shape[1])]
        self.mode_shapes = vectors / (peaks / np.abs(peaks))
        self.extend(self.mode_shapes, _SHAPE_TOLERANCE)

    def extend(self, vectors, tolerance) -> int:
        added = self.reduction.extend(vectors, tolerance)
        if self.reduction.size > _MOST_SHAPES:
            raise ValueError(f'{self.label}: the states need more than {_MOST_SHAPES} shapes: the drive reaches too many '
                             'resonances at once. Take a smaller range of drive or frequency, or a larger state_tolerance')
        return added

    def follower(self) -> CurveFollower:
        rates = self.reduction.growth_rates(self.omega - self.operator.reference, *(np.zeros((self.reduction.size,) * 2),) * 2)
        self.rest_rate = complex(rates[slow_rates(rates, self.omega)][0])
        slowest = -self.rest_rate.real
        if not slowest > _NO_LOSS * self.omega:
            raise ValueError(f'{self.label}: the film has no loss (slowest decay rate {slowest:.3g} 1/s): a driven film '
                             'then never settles into a steady state. Give it a loss_factor, a port or a PML')
        options = self.options
        return CurveFollower(self.reduction, options['parameter'], drive=options.get('drive', 1.0),
                             loss_rate=slowest, max_steps=options['max_steps'],
                             span=None if self.over_drive else options['high'] - options['low'],
                             checkpoint=lambda text: self.checkpoint(f"round {self.counts['rounds']}: {text}"))

    def modes_out_of_reach(self, states) -> bool:
        """Whether the farthest resonance found lies beyond twice the largest frequency shift of the states."""
        shapes = self.reduction.coordinates_of(self.mode_shapes)
        mass = np.einsum('ik,ij,jk->k', shapes, self.reduction.mass, shapes)
        shapes = shapes / np.sqrt(mass)
        reach = 0.0
        for state in states:
            steady, double = self.reduction.stretching_terms(state.coordinates, state.detuning)
            strength = (np.linalg.norm(shapes.T @ steady @ shapes, 2)
                        + np.linalg.norm(shapes.T @ double @ shapes.conj(), 2))
            reach = max(reach, strength / (2.0 * state.omega))
        self.reach = reach
        half = self._half_range()
        return bool(np.abs(self.modes - self.omega).max() > 2.0 * reach + half)

    def _half_range(self) -> float:
        return 0.0 if self.over_drive else 0.5 * (self.options['high'] - self.options['low'])

    # ---- curves ----
    def curve_from_rest(self, follower, omega, high) -> object:
        """The curve over the drive from zero at an angular frequency until the load factor `high`."""
        detuning = omega - self.operator.reference
        matrix, _, load, _ = self.reduction.linear(detuning)
        linear = np.linalg.solve(matrix, load)
        if not np.any(linear != 0.0):
            raise ValueError(f'{self.label}: nothing drives the film (no load, no incident port mode)')
        shift = np.linalg.norm(np.linalg.solve(matrix, self.reduction.force(linear, detuning))) / np.linalg.norm(linear)
        low = min(self.options['smallest_drive'], high) * 1e-2
        if shift > 0.0:
            low = min(low, math.sqrt(_START_SHIFT / shift))
        over_drive = CurveFollower(self.reduction, DRIVE, detuning=detuning, loss_rate=follower.loss_rate,
                                   max_steps=follower.max_steps, checkpoint=follower.checkpoint)
        z = over_drive.newton(real_state(low * linear), low)
        if z is None:
            raise CurveError('the state at the lowest drive did not converge')
        curve = over_drive.follow(z, low, 1.0, 0.0, high, self._too_large(high))
        follower.n_steps += over_drive.n_steps
        return over_drive, curve

    def _too_large(self, end):
        limit = self.options['largest_amplitude']
        if not limit:
            return None

        def stop(node):
            peak = self.peak_of(self.reduction.full(node.amplitudes))
            if peak > limit and node.parameter <= end:
                raise CurveError(f'the largest deflection reaches {peak:.4g} m, above largest_displacement ({limit:.4g} m), '
                                 'before the curve ends')
            return peak > limit
        return stop

    def curves(self, follower, seeds=True) -> list:
        """The curve from zero drive (a frequency sweep: those through the states that a rising drive reaches at the ends
        of the range), then with `seeds` the curves through states apart from them."""
        self.touching = False
        options = self.options
        if self.over_drive:
            beyond = options['high'] * math.sqrt(options['follow_beyond'])
            found = [self.curve_from_rest(follower, self.omega, beyond)[1]]
            low, high = 0.0, beyond
        else:
            low, high = self._range()
            found = []
            for omega, direction in ((options['low'], 1.0), (options['high'], -1.0)):
                over_drive, curve = self.curve_from_rest(follower, omega, options['drive'])
                for z, _ in over_drive.crossings(curve, options['drive']) or ():
                    self._join(follower, found, z, self.parameter(omega), direction, low, high)
        if not (seeds and options['search_isolated']):
            return found
        shapes = self.reduction.coordinates_of(self.mode_shapes)
        inverse = np.linalg.pinv(shapes)
        for level in self._search_levels():
            parameter = self.parameter(level)
            known = [z for curve in found for z, _ in follower.crossings(curve, parameter)]
            largest = np.max([np.abs(inverse @ node.amplitudes) for curve in found for node in curve.nodes], axis=0)
            self.checkpoint(f'looking for further states at level {level:.6g}')
            for z in follower.more_states(parameter, known, shapes, largest):
                self._join(follower, found, z, parameter, 1.0, low, high)
        return found

    def _join(self, follower, found, z, parameter, direction, low, high) -> None:
        """Add the curve through a state unless a found one holds it; an open curve is followed both ways."""
        for curve in found:
            if any(distance(z, other) <= 1e-5 for other, _ in follower.crossings(curve, parameter)):
                return
        curve = follower.follow(z, parameter, direction, low, high, self._too_large(high))
        if not curve.closed and low < parameter < high:   # an end of the range is an end of the curve
            back = follower.follow(z, parameter, -direction, low, high, self._too_large(high))
            curve = _joined(follower, back, curve)
        found.append(curve)

    def _search_levels(self) -> list:
        options = self.options
        if options['levels'] is not None:
            levels = sorted(set(options['levels']))
            if len(levels) <= 2 * _SEARCH_LEVELS:
                return levels
            return [levels[index] for index in np.unique(np.linspace(0, len(levels) - 1, 2 * _SEARCH_LEVELS,
                                                                     dtype=int))]
        share = np.arange(1, _SEARCH_LEVELS + 1) / _SEARCH_LEVELS
        if self.over_drive:
            return list(options['high'] * np.sqrt(share))
        return list(options['low'] + (share - 0.5 / _SEARCH_LEVELS) * (options['high'] - options['low']))

    # ---- states ----
    def _state(self, follower, z, parameter, curve, branch, fold=0) -> SteadyState:
        (drive, detuning), omega = follower.drive_and_detuning(parameter), follower.omega(parameter)
        rates = follower.rates(z, parameter)
        return SteadyState(drive, omega, detuning, complex_state(z), curve, branch, fold,
                           complex(rates[slow_rates(rates, omega)][0]))

    def probe_states(self, follower, curves) -> list:
        """A few states per curve inside the range and its folds, for the basis. What lies beyond the range (follow_beyond)
        is only the way back into it: it takes no shapes of its own."""
        states = []
        low, high = self._range()
        for number, curve in enumerate(curves, start=1):
            nodes = curve.nodes
            picked = [index for index, node in enumerate(nodes) if node.fold][:2 * _PROBE_STATES]
            inside = [index for index, node in enumerate(nodes) if low <= node.parameter <= high] or [len(nodes) - 1]
            spread = np.array(inside)[np.unique(np.linspace(0, len(inside) - 1, _PROBE_STATES + 1, dtype=int))]
            for index in sorted({*picked, *spread.tolist()}):
                node = nodes[index]
                states.append(self._state(follower, node.z, node.parameter, number, node.branch, node.fold))
        return states

    def reported_states(self, follower, curves) -> list:
        options, states = self.options, []
        low, high = self._range()
        for number, curve in enumerate(curves, start=1):
            if options['levels'] is None:
                for z, parameter, branch, fold in follower.points_along(curve, options['n_points'], low, high):
                    states.append(self._state(follower, z, parameter, number, branch, fold))
                continue
            for level in options['levels']:
                for z, branch in follower.crossings(curve, self.parameter(level)):
                    states.append(self._state(follower, z, self.parameter(level), number, branch))
            for node in curve.folds:
                if low <= node.parameter <= high:
                    states.append(self._state(follower, node.z, node.parameter, number, node.branch, node.fold))
        return states

    def residuals(self, states) -> tuple:
        """(d = T^-1 residual, W) as columns; the errors of the module header go into the states."""
        solutions = self.reduction.full(np.stack([state.coordinates for state in states], axis=1))
        residuals, drives = np.empty_like(solutions), np.empty(len(states))
        for index, state in enumerate(states):
            if index % 10 == 0:
                self.checkpoint(f"round {self.counts['rounds']}: {len(states)} states in the full equation")
            vector = solutions[:, index]
            load = state.drive * self.operator.load_at(state.omega)
            force = self.first_harmonic(vector, state.omega)[0]
            residuals[:, index] = self.operator.apply(state.detuning, vector) + force - load
            state.energy = self._energy(state.omega, vector, force)
            state.stretching_loss = 0.5 * state.omega * float(np.imag(np.vdot(vector, force)))
            drives[index] = abs(load @ vector)
        corrections = self.solve(residuals)
        sizes = self.reduction.split_norm(corrections) / self.reduction.split_norm(solutions)
        slow = np.abs(np.sum(corrections * residuals, axis=0)) / drives
        for state, size, share in zip(states, sizes, slow):
            state.field_error, state.drive_error = float(size), float(share)
        return corrections, solutions

    def _energy(self, omega, vector, force) -> float:
        """Cycle average of the kinetic, strain and stretching energy: 1/4 Re W^H (omega^2 M W + K W + 1/2 F1). The last
        term is 1/2 int N : (1/2 grad w x grad w) of one harmonic, 1/8 Re W^H F1, split over the dofs for `images`."""
        operator = self.operator
        parts = np.real(vector.conj() * (omega * omega * (operator.mass @ vector) + operator._stiffness_product(vector)
                                         + 0.5 * force))
        images = self.options.get('images')
        return 0.25 * float(np.sum(parts if images is None else images * parts))

    def rate_corrections(self, states) -> list:
        """T^-1 of the full residual of the least damped disturbance of the states nearest a change of stability, where
        it is not small (module header step 3)."""
        chosen = sorted((state for state in states if not state.fold), key=lambda state: abs(state.rate))[:_RATE_STATES]
        columns = []
        for state in chosen:
            slopes = self.reduction.force_and_slopes(state.coordinates, state.detuning)[1:]
            rates, vectors = self.reduction.growth_rates(state.detuning, *slopes, vectors=True)
            least = int(np.flatnonzero(slow_rates(rates, state.omega))[0])
            base = self.reduction.full(state.coordinates)
            parts = [complex_state(part) for part in (vectors[:, least].real, vectors[:, least].imag)]
            rate = rates[least]
            mixed = (rate.real * parts[0] - rate.imag * parts[1], rate.real * parts[1] + rate.imag * parts[0])
            for part, flow in zip(parts, mixed):
                if not np.any(part != 0.0):
                    continue
                vector = self.reduction.full(part)
                size = self.reduction.split_norm(vector)[0]
                step = 0.1 * self.reduction.split_norm(base)[0] / size      # F1 is cubic: this difference is exact
                slope = ((self.first_harmonic(base + step * vector, state.omega)[0]
                          - self.first_harmonic(base - step * vector, state.omega)[0])
                         / (2.0 * step) - step ** 2 * self.first_harmonic(vector, state.omega)[0])
                residual = self.operator.apply(state.detuning, vector) + slope - self._flow(state.omega, flow)
                correction = self.reduction.beside_basis(self.solve(residual))[:, 0]
                if self.reduction.split_norm(correction)[0] > _RATE_TOLERANCE * size:
                    columns.append(correction)
        return columns

    def _flow(self, omega, coordinates) -> np.ndarray:
        """j T'(omega) of a disturbance on the mesh."""
        operator, vector = self.operator, self.reduction.full(coordinates)
        result = -2.0 * omega * (operator.mass @ vector)
        if operator.damping is not None:
            result = result + 1j * (operator.damping @ vector)
        if operator.has_ports:
            slopes = operator.port_weights(omega)[1]
            result = result + sum(weight * (matrix @ vector) for weight, matrix in zip(slopes, operator.port_matrices))
        return 1j * result

    # ---- the run ----
    def run(self) -> SteadyStates:
        started = time.perf_counter()
        n_modes = _FIRST_MODES
        self.extend(self.factorize(), _SHAPE_TOLERANCE)
        self.resonances(n_modes)
        final, states, rates_checked, warnings = False, [], False, []
        while True:
            self.counts['rounds'] += 1
            if self.counts['rounds'] > _MOST_ROUNDS:
                worst = max(states, key=lambda state: max(state.field_error, state.drive_error))
                raise ValueError(f'{self.label}: the states did not settle within {_MOST_ROUNDS} rounds (errors '
                                 f'{worst.field_error:.2g} and {worst.drive_error:.2g}, state_tolerance {self.tolerance:.2g}). Raise '
                                 'state_tolerance above these errors, or take a smaller range of drive or frequency')
            follower = self.follower()
            try:
                curves = self.curves(follower, seeds=final)
                states = self.reported_states(follower, curves) if final else self.probe_states(follower, curves)
            except CurveError as exc:
                raise ValueError(f'{self.label}: {exc}') from None
            if not states:
                raise ValueError(f'{self.label}: no state lies inside the range asked for')
            if not self.modes_out_of_reach(states) and n_modes < min(self.most_modes, self.operator.free.size - 2):
                n_modes = 2 * n_modes
                self.resonances(n_modes)
                continue
            corrections, solutions = self.residuals(states)
            errors = np.array([max(state.field_error, state.drive_error) for state in states])
            late = errors > self.tolerance
            if late.any():
                self._add(corrections[:, late], solutions[:, late])
                continue
            if not rates_checked:
                columns = self.rate_corrections(states)
                if columns:
                    self.extend(np.stack(columns, axis=1), 1e-2)
                    continue
                rates_checked = True
            if final:
                break
            final = True
        if not self.modes_out_of_reach(states):
            warnings.append(f'the stretching shifts the film by up to {self.reach / (2.0 * math.pi):.4g} Hz, as far as '
                            f'{len(self.modes)} resonances lie: a slow growth of one farther off could be missed')
        result = SteadyStates(self.options['parameter'], states, solutions, n_curves=len(curves), warnings=warnings,
                              rest_rate=self.rest_rate)
        (low, high), offset = self._range(), 0.0 if self.over_drive else self.operator.reference
        if self.over_drive:
            result.beyond = [(node.fold, node.parameter) for node in curves[0].folds if node.parameter > high]
        for number, curve in enumerate(curves, start=1):
            result.crossings += [(number, offset + value) for value in curve.crossings if low <= value <= high]
            result.pulsings += [(number, offset + value) for value in curve.pulsings if low <= value <= high]
        self.judge(result, states, solutions)
        result.info = {**self.counts, 'shapes': self.reduction.size, 'modes': len(self.modes),
                       'in_plane_solves': 0 if self.stretching is None else int(self.stretching.n_evaluations),
                       'steps': follower.n_steps,
                       'field_error': float(max(state.field_error for state in states)),
                       'drive_error': float(max(state.drive_error for state in states)),
                       'seconds': time.perf_counter() - started}
        return result

    def judge(self, result, states, solutions) -> None:
        """What the equation leaves out, at the largest state: the in-plane inertia, the motion at 3 omega."""
        self._judge_inertia(result, states, solutions)
        if self.options['third_harmonic']:
            result.third_harmonic = self.third_harmonic(solutions, states)

    def _judge_inertia(self, result, states, solutions) -> None:
        largest = int(np.argmax(self.reduction.split_norm(solutions)))
        omega = states[largest].omega
        energy, _, moved = self.stretching.harmonic_terms(solutions[:, largest])
        share = omega * omega * moved / energy if energy > 0.0 else 0.0     # the same at every amplitude of a shape
        if share > INERTIA_WARN:
            result.warnings.append(inertia_text(
                f'the largest state, at {omega / (2.0 * math.pi):.6g} Hz ({100.0 * min(share, 1.0):.0f} %): {INERTIA_CONSEQUENCE}'))

    def _add(self, corrections, solutions) -> None:
        """Join the leading part of the corrections (relative to their states) to the basis."""
        sizes = self.reduction.split_norm(solutions)
        scaled = self.reduction.beside_basis(corrections / sizes)
        parts = np.concatenate((scaled.real, scaled.imag), axis=1)
        root = np.sqrt(self.operator.weights)[:, None]
        left, values, _ = np.linalg.svd(root * parts, full_matrices=False)
        kept = values > max(0.03 * values[0], 0.1 * self.tolerance)
        kept[0] = True
        if not self.extend(left[:, kept] / root, 1e-6):
            raise ValueError(f'{self.label}: the states stopped improving on the mesh (error above the tolerance '
                             f'{self.tolerance:.2g}): raise state_tolerance')

    def third_harmonic(self, solutions, states) -> float:
        """Largest |W3| / largest |W| of the state with the largest deflection: one more factor, at 3 omega."""
        index = int(np.argmax([self.peak_of(solutions[:, column]) for column in range(len(states))]))
        vector, omega = solutions[:, index], states[index].omega
        double = self.first_harmonic(vector)[2][1]
        force = self.stretching.tension_stiffness(0.5 * double) @ vector
        self.system.solve(3.0 * omega)
        self.counts['factorizations'] += 1
        third = self.solve(-force)[:, 0]
        return self.peak_of(third) / self.peak_of(vector)


class _BiasedRun(_Run):
    """_Run about the rest shape `rest` of the film (biased_vibration.py). options besides: electrode_volts (per electrode
    the complex amplitude at load factor 1)."""
    most_modes = 24           # every pair of shapes costs three solves and two complex vectors

    def __init__(self, rest, system, stretching, options, peak_of, checkpoint, label):
        self.rest = rest
        self._releases = []
        super().__init__(system, stretching, options, peak_of, checkpoint, label)

    def _operator(self, *band, **options) -> BiasedOperator:
        return BiasedOperator(self.system, *band, **options)

    def _reduction(self) -> BiasedReduction:
        """Factors the film at rest and at twice the drive frequency (middle of the band)."""
        operator, pencil = self.operator, self.system.pencil
        size = operator.free.size
        solve_static, release = self.rest.static_solver()
        self._releases.append(release)
        matrix = pencil.reduced(2.0 * self.omega)
        ports = self.system.frequency_terms(2.0 * self.omega)[0]
        if ports is not None:
            matrix = matrix + ports.tocsr()[pencil.free][:, pencil.free]
        factor = self.system.linear_solver.factorize_host(matrix, symmetric=True)
        self._releases.append(getattr(factor, 'release', lambda: None))
        self.counts['factorizations'] += 2

        def static(loads):
            self.counts['solves'] += loads.shape[1]
            return np.stack([solve_static(column) for column in loads.T], axis=1)

        def double(loads):
            self.counts['solves'] += loads.shape[1]
            block = np.zeros((pencil.free.size, loads.shape[1]), dtype=np.complex128)
            block[:size] = loads
            return np.asarray(factor.solve_host_block(block))[:size]
        self.force_model = BiasedForce(self.rest, static, double, self.omega, operator.mass, self.label)
        return BiasedReduction(operator, self.force_model)

    def modes_out_of_reach(self, states) -> bool:
        """Whether the nonlinear stiffness, as a share `part` of that of the shapes (2 x the largest over the states), leaves
        every resonance that was not found away from the drive. A rise of the tension shifts all by the same share."""
        shapes = self.reduction.coordinates_of(self.mode_shapes)
        mass = np.einsum('ik,ij,jk->k', shapes, self.reduction.mass, shapes)
        shapes = shapes / (np.sqrt(mass) * np.abs(self.modes))
        part = 0.0
        for state in states:
            steady, double = self.reduction.stretching_terms(state.coordinates, state.detuning)
            part = max(part, 2.0 * (np.linalg.norm(shapes.T @ steady @ shapes, 2)
                                    + np.linalg.norm(shapes.T @ double @ shapes.conj(), 2)))
        self.reach = 0.25 * part * self.omega
        found, half = np.abs(self.modes - self.omega).max(), self._half_range()
        above = part < 1.0 and (self.omega + found) * math.sqrt(1.0 - part) > self.omega + half
        below = self.omega - found
        return bool(above and (below <= 0.0 or below * math.sqrt(1.0 + part) < self.omega - half))

    def _too_large(self, end):
        """A curve also ends, without an error, where the swing has used up _CONTACT of a gap (self.touching: in the
        range, in the last round)."""
        own, film = super()._too_large(end), self.force_model.film
        if film is None:
            return own
        room = self.rest.point.gaps - film.dielectric

        def stop(node):
            if own is not None and own(node):
                return True
            if float(np.max(np.abs(film.matrix @ self.reduction.full(node.amplitudes)) / room)) <= _CONTACT:
                return False
            self.touching = self.touching or node.parameter <= end
            return True
        return stop

    def first_harmonic(self, vector, omega=None) -> tuple:
        """(F1, the part of it from X2, (X0, X2))."""
        force, from_double, *self._slaved = self.force_model.first_harmonic(vector, omega)
        return force, from_double, self._slaved

    def _energy(self, omega, vector, force) -> float:
        """Of the motion about rest: that of the film less the work of the voltage sources and static loads. With X0 and X2 =
        1/8 Re W^H F1 as in _Run, and twice the kinetic energy of X2 more."""
        double, images = self._slaved[1], self.options.get('images')
        moving = np.real(double.conj() * (self.operator.mass @ double))
        return super()._energy(omega, vector, force) + 2.0 * omega * omega * float(
            np.sum(moving if images is None else images * moving))

    def judge(self, result, states, solutions) -> None:
        """result.neglected: 'largest' (|w| [m] of the largest state), 'gap' (smallest share of the gap left over by a state),
        'crowding' (error from a resonance near twice the drive frequency, worst state: share of F1 from X2 x twice the
        nonlinear shift and rate / distance of that resonance) with 'double_distance' [Hz], and the shares of
        BiasedForce.neglected at the state of the largest deflection, the alternating one also at the smallest state under the
        largest drive."""
        model, mass = self.force_model, self.operator.mass
        if self.touching:
            result.warnings.append(f'a curve of states ends where the film swings through {100.0 * _CONTACT:.0f} % of its gap to '
                                   'an electrode: larger states are not listed')
        if self.stretching is not None:
            self._judge_inertia(result, states, solutions)
        room, crowding, distance = [], 0.0, math.inf
        for index, state in enumerate(states):
            vector = solutions[:, index]
            force, from_double, steady, double = model.first_harmonic(vector, state.omega)
            room.append(model.closest((steady, vector, double)))
            kinetic = abs(double @ (mass @ double)) * 4.0 * state.omega
            if not kinetic > 0.0:
                continue
            load = state.drive * self.operator.load_at(state.omega)
            back = abs(np.vdot(vector, from_double))
            share = back / (abs(np.vdot(vector, force)) + abs(np.vdot(vector, load)))
            # how far the nonlinear force moves a resonance, and how fast a disturbance grows or beats
            moved = (abs(np.vdot(vector, force - from_double)) + back) / (
                2.0 * state.omega * np.vdot(vector, mass @ vector).real) + abs(state.rate)
            apart = abs(double @ model.loads(vector)[1]) / kinetic
            if share * 2.0 * moved / apart >= crowding:
                crowding, distance = share * 2.0 * moved / apart, apart / (2.0 * math.pi)
        result.neglected = {'gap': min(room), 'crowding': crowding, 'double_distance': distance}
        if min(room) <= 0.0:
            return
        peaks = np.array([self.peak_of(solutions[:, index]) for index in range(len(states))])
        drives = np.array([state.drive for state in states])
        result.neglected['largest'] = float(peaks.max())
        largest, strongest = int(np.argmax(peaks)), np.flatnonzero(drives >= drives.max() * (1.0 - 1e-9))
        volts = self.options.get('electrode_volts')
        triple = None
        chosen = [largest]
        if volts is not None and np.any(volts != 0.0):
            chosen.append(int(strongest[np.argmin(peaks[strongest])]))
        for number, index in enumerate(dict.fromkeys(chosen)):
            state, vector = states[index], solutions[:, index]
            if number == 0 and self.options['third_harmonic']:
                self.system.solve(3.0 * state.omega)
                self.counts['factorizations'] += 1
                triple = self.solve
            elif number:
                triple = None
            scale = self.options.get('drive_scale')
            factor = state.drive * (1.0 if scale is None else scale(state.omega))
            shares = model.neglected(vector, state.omega, state.drive * self.operator.load_at(state.omega),
                                     None if volts is None else factor * volts, triple)
            third = shares.pop('third_harmonic')
            if third is not None:
                result.third_harmonic = self.peak_of(third) / self.peak_of(vector)
            if number:
                shares = {'alternating': max(shares['alternating'], result.neglected['alternating'])}
            result.neglected.update(shares)

    def release(self) -> None:
        for release in self._releases:
            release()
        if hasattr(self, 'operator'):
            self.operator.release()


def _joined(follower, back, ahead):
    """One curve from two that start at the same state in opposite directions: `back` reversed, then `ahead`."""
    from .solution_curves import Curve, Node
    nodes = []
    for node in reversed(back.nodes[1:]):
        nodes.append(Node(node.z, node.parameter, -node.tangent_z, -node.tangent_p, node.z_scale, node.p_scale,
                          node.rates, node.omega, fold=node.fold))
    nodes += ahead.nodes
    branch = 1
    for node, new in zip(nodes[:-1], nodes[1:]):
        node.branch = branch
        branch += bool(node.fold)
        node.step = follower._distance(node, new)
    nodes[-1].branch = branch
    return Curve(nodes, crossings=back.crossings[::-1] + ahead.crossings, pulsings=back.pulsings + ahead.pulsings)


def solve_steady_states(system, stretching, options, peak_of, checkpoint, label, rest=None) -> SteadyStates:
    """All steady states the options ask for (_Run) on an assembled system. peak_of(free-dof vector) -> largest |w| [m];
    checkpoint(text): progress, may raise to cancel. rest: the rest_shape.RestShape of a film that rests deflected or under a
    bias (stretching may be None then); the solutions come with the in-plane unknowns behind w, as the free dofs of the system."""
    if rest is not None:
        run = None
        try:
            run = _BiasedRun(rest, system, stretching, options, peak_of, checkpoint, label)
            result = run.run()
            result.solutions = np.concatenate((result.solutions, run.operator.extras(result.solutions)))
            return result
        finally:
            if run is not None:
                run.release()
            _clear(run)
            if stretching is not None:
                stretching.release()
    run = _Run(system, stretching, options, peak_of, checkpoint, label)
    try:
        return run.run()
    finally:
        _clear(run)
        stretching.release()


def _clear(run) -> None:
    if run is not None:
        for part in (getattr(run, 'operator', None), getattr(run, 'reduction', None), run):
            if part is not None:   # scipy's root searches keep their function, and so the curves, in a cycle
                vars(part).clear()
