"""Fatigue results of the solids: life per cycle from the inelastic strain or work a nonlinear solid gains in its last
complete cycle (CycleFatigue), Miner damage of the stress history or of a repeated static load at every stress point
(StressFatigue), the life of a recorded probe history (history_table), and their tables and display fields. The laws and
the counting: fatigue_laws.py."""
# A solver calls record_fatigue(self, t) wherever it samples its probes and reset_fatigue(self) where it clears them;
# checks hang on its fatigue_checks. Everything here belongs to the run, not to a shown snapshot: a restored snapshot
# shows the fatigue fields of the whole run (as probe series are those of the run).
# CycleFatigue: accumulated quantity Q (equivalent inelastic strain or inelastic work density, element means) at the
# cycle ends t_k = cycle_start + k cycle_period, linear between the two time steps around each; the change of the last
# complete cycle goes into the law, its difference to the cycle before says whether the response has settled. Kept per
# element (or for the one average): the last sample and three cycle ends, and the same from before that sample: a
# repeated time (the last step taken again at the end of a run) replaces the sample and the cycle ends it gave.
# StressFatigue in time: a signed scalar of the stress of every sample point goes through an online rainflow counter
# (RainflowDamage), so a history is never stored; the last sample waits outside the counter because a solver may
# repeat a time (coupled iterations, the flush at the end of a run). Stationary: the solved state S cycled between S
# and R S (proportional loading of a linear solid).
# The sign of a scalar: signed_von_mises takes that of the trace, signed_max_principal is the principal stress of the
# largest magnitude. Both flip at random in a state near pure shear and then count cycles that do not exist, or halve
# real ones; the largest such value per point is kept and reported (a stress component has no such ambiguity).
import copy
import math
from typing import NamedTuple

import numpy as np

from ...core.backend import to_host
from ...core.model_check import model_check_of
from ...core.renderer import FieldInfo
from ...core.solver_base import ResultNotSolved
from .fatigue_laws import RainflowDamage, damage_per_cycle, rainflow_cycles
from .stress_measures import equivalent_stress, principal_stresses_2d, principal_stresses_3d, stress_components

FATIGUE_DAMAGE, FATIGUE_LIFE = 'fatigue_damage', 'fatigue_log10_life'
FATIGUE_FIELDS = (FATIGUE_DAMAGE, FATIGUE_LIFE)
SHOWN_LOG_LIFE = 12.0       # log10 of the largest life the field shows (an undamaged element lives for ever)
SHOWN_LOG_LIFE_LOW = -3.0   # and of the shortest (a static failure has none)
FATIGUE_FIELD_INFOS = {
    FATIGUE_DAMAGE: FieldInfo(FATIGUE_DAMAGE, 'Fatigue damage per load cycle or history', unit='1', cmap='inferno',
                              parity='even', on_request=True),
    FATIGUE_LIFE: FieldInfo(FATIGUE_LIFE, f'Fatigue life, log10 (shown up to {SHOWN_LOG_LIFE:g})', unit='1',
                            cmap='viridis', parity='even', on_request=True)}

SIGNED_VON_MISES, SIGNED_MAX_PRINCIPAL = 'signed_von_mises', 'signed_max_principal'
SIGNED_MEASURES = (SIGNED_VON_MISES, SIGNED_MAX_PRINCIPAL)
_SHEAR_BAND = 0.1        # relative trace / difference of the extreme principal stresses that is "near pure shear"
_SHEAR_SHARE = 0.5       # near-shear value / largest value of the cycle from which on the table warns
STRESS_UNIT, STRAIN_UNIT = 'Pa', '1'   # units of the histories history_table takes
SAME_TIME = 1e-9         # relative difference of two times that are one
AVERAGE, LOCAL = 'average', 'local'
STRAIN_RANGE, ACCUMULATED = 'range', 'accumulated'
STRAIN_QUANTITY, WORK_QUANTITY = 'equivalent_inelastic_strain', 'inelastic_work_density'


# ---- the solver's side ----
def record_fatigue(physics, t) -> None:
    """Hand the committed state at time t to every fatigue check of a solid that follows time."""
    for check in getattr(physics, 'fatigue_checks', ()):
        check.sample(physics, t)


def reset_fatigue(physics) -> None:
    """Forget every recorded history (a rerun on a kept build)."""
    for check in getattr(physics, 'fatigue_checks', ()):
        check.reset()


def _field_checks(physics) -> list:
    return [check for check in getattr(physics, 'fatigue_checks', ()) if check.has_field]


def fatigue_fields(physics) -> dict:
    """The FATIGUE_FIELD_INFOS a renderer of `physics` lists: those of a solid with a check per element."""
    return FATIGUE_FIELD_INFOS if _field_checks(physics) else {}


def fatigue_field(physics, name) -> np.ndarray:
    """(n_elements,) values of a FATIGUE_FIELDS name: the largest damage of the element over the checks, or log10 of
    the life 1 / damage (limited); no damage outside the checks and before the first complete cycle."""
    damage = np.zeros(int(physics.domain.n_elements))
    for check in _field_checks(physics):
        np.maximum(damage, check.element_damage(physics), out=damage)
    if name == FATIGUE_DAMAGE:
        return damage
    with np.errstate(divide='ignore'):
        return np.clip(-np.log10(damage), SHOWN_LOG_LIFE_LOW, SHOWN_LOG_LIFE)


def _same_time(t, other) -> bool:
    return abs(t - other) <= SAME_TIME * max(abs(t), abs(other))   # 0 == 0


def _centroid(physics, element) -> list:
    return [float(value) for value in physics.domain.host_centroids()[int(element)]]


def _table(row, units, warnings, **extras) -> dict:
    """One-row 'table' of {column: value}, every column also as an extra of its name."""
    return {'kind': 'table', 'columns': list(row), 'units': [units[name] for name in row], 'rows': [list(row.values())],
            'warnings': list(warnings), **row, **extras}


_POSITION_UNITS = {'x': 'm', 'y': 'm', 'z': 'm'}


# ---- low-cycle: change per stabilised cycle ----
class _CycleValues(NamedTuple):
    """Change of the quantity over the last complete cycle and the one before (None: only one complete cycle)."""
    change: np.ndarray
    previous: np.ndarray | None
    cycles: int


class CycleFatigue:
    """One cycle_fatigue feature: law with life(load) (fatigue_laws.CoffinManson, MorrowEnergy, Darveaux) of the
    change per cycle of `quantity`, for every element of the host bool mask `members` ('local') or for their volume
    mean ('average'). strain_measure 'range': the load is half the accumulated strain (one reversal per half
    cycle)."""

    def __init__(self, name, law, quantity, members, evaluation, cycle_period, cycle_start=0.0, tolerance=0.05,
                 strain_measure=STRAIN_RANGE):
        if not (math.isfinite(cycle_period) and cycle_period > 0.0 and math.isfinite(cycle_start)
                and cycle_start >= 0.0):
            raise ValueError(f"cycle fatigue '{name}': needs cycle_period > 0 and cycle_start >= 0, got "
                             f'{cycle_period!r} s, {cycle_start!r} s')
        self.name, self.law, self.quantity = name, law, quantity
        self.members = np.asarray(members, dtype=bool)
        self.average = evaluation == AVERAGE
        self.period, self.start, self.tolerance = float(cycle_period), float(cycle_start), float(tolerance)
        self.load_factor = 0.5 if quantity == STRAIN_QUANTITY and strain_measure == STRAIN_RANGE else 1.0
        self._elements = self._weights = None   # solid elements of the selection, their volumes [m^3]
        self.reset()

    @property
    def has_field(self) -> bool:
        return not self.average

    def reset(self) -> None:
        self._time, self._last = 0.0, None   # the last sample (None: the undeformed state, 0, at t = 0)
        self._ends, self._captured = [], 0   # the last three cycle ends, how many there were
        self._before = None   # (_time, _last, _ends, _captured) before the last sample

    def recorded(self) -> tuple:
        """The history so far, for put_back (a step taken back)."""
        return self._time, self._last, self._ends, self._captured, self._before   # none is changed in place

    def put_back(self, recorded) -> None:
        self._time, self._last, self._ends, self._captured, self._before = recorded

    def _select(self, physics) -> None:
        volumes = physics.element_volumes()
        self._elements = np.flatnonzero(self.members & (volumes > 0.0))
        if not self._elements.size:
            raise ValueError(f"cycle fatigue '{self.name}': no solid element lies in the selection")
        self._weights = volumes[self._elements]

    def sample(self, physics, t) -> None:
        if self._elements is None:
            self._select(physics)
        values = physics.element_history(self.quantity)[self._elements]
        if self.average:
            values = np.array([self._weights @ values / self._weights.sum()])
        if self._last is None:
            self._last = np.zeros_like(values)
        if _same_time(t, self._time):
            if self._before is None:   # the start state
                self._last = values
                return
            self._time, self._last, self._ends, self._captured = self._before
        elif t < self._time:
            raise RuntimeError(f"cycle fatigue '{self.name}': the time went back from {self._time:.9g} s to {t:.9g} s "
                               'within one history')
        self._before = self._time, self._last, self._ends, self._captured
        while True:
            end = self.start + self._captured * self.period
            if end > t and not _same_time(end, t):
                break
            share = min(max((end - self._time) / (t - self._time), 0.0), 1.0)
            self._ends = [*self._ends[-2:], self._last + share * (values - self._last)]
            self._captured += 1
        self._time, self._last = float(t), values

    def _values(self) -> _CycleValues | None:
        """None before the first complete cycle."""
        ends = self._ends
        if len(ends) < 2:
            return None
        if np.any(ends[-1] - ends[-2] < -SAME_TIME * np.abs(ends[-2])):   # only annealing takes strain back
            raise ValueError(f"cycle fatigue '{self.name}': the accumulated inelastic strain fell within the last cycle, "
                             'because metal there passed its annealing_temperature. Let the last cycle begin after the '
                             'last annealing (cycle_start, cycle_period), or use a law of the inelastic work')
        return _CycleValues(ends[-1] - ends[-2], ends[-2] - ends[-3] if len(ends) == 3 else None, self._captured - 1)

    def element_damage(self, physics) -> np.ndarray:
        damage = np.zeros(int(physics.domain.n_elements))
        values = self._values()
        if values is not None:
            damage[self._elements] = damage_per_cycle(self.law.life(self.load_factor * values.change)['life'])
        return damage

    def result(self, physics) -> dict:
        """'table' with one row: the average, or the element with the shortest life."""
        values = self._values()
        if values is None:
            raise ResultNotSolved(f"cycle fatigue '{self.name}': no complete cycle yet (the first one ends at t = "
                                  f'{self.start + self.period:.6g} s, the run is at {self._time:.6g} s)')
        lives = self.law.life(self.load_factor * values.change)
        worst = 0 if self.average else int(np.argmax(values.change))   # every law: life falls with the change
        lives = {name: float(np.asarray(value)[worst]) for name, value in lives.items()}
        change = float(values.change[worst])
        previous = math.nan if values.previous is None else float(values.previous[worst])
        relative = abs(change - previous) / abs(change) if change != 0.0 else math.nan
        unit = '1' if self.quantity == STRAIN_QUANTITY else 'J/m^3'
        row = {**lives, 'damage_per_cycle': float(damage_per_cycle(lives['life'])), 'change_per_cycle': change,
               'previous_change': previous, 'relative_change': relative, 'cycles_solved': values.cycles}
        units = {**dict.fromkeys(row, '1'), 'change_per_cycle': unit, 'previous_change': unit, **_POSITION_UNITS,
                 'averaged_volume': 'm^3'}
        if self.average:
            row['averaged_volume'] = float(self._weights.sum())
        else:
            row.update(zip('xyz', _centroid(physics, self._elements[worst])))
        return _table(row, units, self._warnings(change, relative, values), quantity=self.quantity)

    def _warnings(self, change, relative, values) -> list:
        texts = []
        if not change > 0.0:
            texts.append('nothing yields or creeps in the last cycle: the law gives an infinite life, which says '
                         'nothing about high-cycle fatigue (stress_fatigue)')
        elif values.previous is None:
            texts.append('only one complete cycle was solved: nothing shows that the response has settled; run at '
                         'least two more')
        elif relative > self.tolerance:
            texts.append(f'not stabilised after {values.cycles} cycles: the change per cycle still differs by '
                         f'{relative:.3g} between the last two (stated tolerance {self.tolerance:g}); '
                         'solve more cycles before using the life')
        return texts


# ---- high-cycle: stress at a point ----
def signed_stress(measure, components) -> tuple:
    """(scalar [Pa], bool where its sign is ambiguous: near pure shear) of a SIGNED_MEASURES name or a stress component
    from the stress components in stress_measures order (2D: 4, 3D: 6)."""
    dimensions = 2 if len(components) == 4 else 3
    names = stress_components(dimensions)
    if measure in names:
        values = np.asarray(components[names.index(measure)], dtype=np.float64)
        return values, np.zeros(values.shape, dtype=bool)
    if measure == SIGNED_VON_MISES:
        size = equivalent_stress('von_mises', components)
        trace = np.sum([np.asarray(value, dtype=np.float64) for value in components[:3]], axis=0)
        return np.where(trace < 0.0, -size, size), (np.abs(trace) < _SHEAR_BAND * size)
    if measure != SIGNED_MAX_PRINCIPAL:
        raise ValueError(f"unknown fatigue stress {measure!r}; valid: {', '.join((*SIGNED_MEASURES, *names))}")
    components = [np.asarray(value, dtype=np.float64) for value in components]
    first, _, third = (principal_stresses_2d if dimensions == 2 else principal_stresses_3d)(*components)
    opposite = (first > 0.0) & (third < 0.0)
    return (np.where(first >= -third, first, third),
            opposite & (np.abs(first + third) < _SHEAR_BAND * np.maximum(first, -third)))


class _PointDamage(NamedTuple):
    """Per stress point: Miner damage of one repeat, its most damaging cycle, counted cycles, largest value of
    ambiguous sign."""
    damage: np.ndarray
    amplitude: np.ndarray
    mean: np.ndarray
    cycles: np.ndarray
    ambiguous: np.ndarray


class StressFatigue:
    """One stress_fatigue feature: law fatigue_laws.StressLife on the scalar `measure` (signed_stress) of the stress at
    every sample point (stress_samples) of the elements of the host bool mask `members`. load_ratio None: the history
    from start_time on, counted online; at_rest: the solid is free of stress at t = 0 and samples only the end of its
    steps. A number: the static state S cycled between S and load_ratio x S."""
    has_field = True

    def __init__(self, name, law, measure, members, load_ratio=None, start_time=0.0, critical_damage=1.0,
                 at_rest=False):
        self.name, self.law, self.measure = name, law, measure
        self.members = np.asarray(members, dtype=bool)
        self.load_ratio = load_ratio
        self.start_time, self.critical_damage, self.at_rest = float(start_time), float(critical_damage), bool(at_rest)
        self._points = self._elements = None   # flat sample indices of the selection, their mesh elements
        self.reset()

    def reset(self) -> None:
        self._counter = self._pending = self._ambiguous = self._evaluated = None
        self._first_time = self._time = None

    def recorded(self) -> tuple:
        """The history so far, for put_back (a step taken back)."""
        return copy.deepcopy((self._counter, self._ambiguous)), (self._pending, self._first_time, self._time)

    def put_back(self, recorded) -> None:
        self._counter, self._ambiguous = copy.deepcopy(recorded[0])
        self._pending, self._first_time, self._time = recorded[1]
        self._evaluated = None

    def _scalar(self, physics) -> tuple:
        """signed_stress at the selected points of the shown state."""
        samples = physics.stress_samples()
        if self._points is None:
            shape = samples.stresses[0].shape
            elements = np.broadcast_to(np.asarray(samples.elements)[:, None], shape).reshape(-1)
            self._points = np.flatnonzero(self.members[elements])
            if not self._points.size:
                raise ValueError(f"stress fatigue '{self.name}': no solid element lies in the selection")
            self._elements = elements[self._points]
        return signed_stress(self.measure, [np.asarray(to_host(values), dtype=np.float64).reshape(-1)[self._points]
                                            for values in samples.stresses])

    def sample(self, physics, t) -> None:
        if self.load_ratio is not None or (t < self.start_time and not _same_time(t, self.start_time)):
            return
        values, ambiguous = self._scalar(physics)
        if self._counter is None:
            self._counter = RainflowDamage(values.size, self.law)
            self._ambiguous = np.zeros(values.size)
            self._first_time = float(t)
            if self.at_rest and self.start_time == 0.0 and t > 0.0:
                self._counter.push(np.zeros(values.size))
                self._first_time = 0.0
        elif t > self._time and not _same_time(t, self._time):
            self._counter.push(self._pending)
        elif not _same_time(t, self._time):
            raise RuntimeError(f"stress fatigue '{self.name}': the time went back from {self._time:.9g} s to {t:.9g} s "
                               'within one history')
        np.maximum(self._ambiguous, np.where(ambiguous, np.abs(values), 0.0), out=self._ambiguous)
        self._time, self._pending, self._evaluated = float(t), values, None

    def _evaluate(self, physics) -> _PointDamage | None:
        """None before the first sample of a history."""
        if self.load_ratio is not None:
            values, ambiguous = self._scalar(physics)
            amplitude = 0.5 * abs(1.0 - self.load_ratio) * np.abs(values)
            mean = 0.5 * (1.0 + self.load_ratio) * values
            return _PointDamage(damage_per_cycle(self.law.cycles(amplitude, mean)), amplitude, mean,
                                np.ones(values.size), np.where(ambiguous, np.abs(values), 0.0))
        if self._counter is None:
            return None
        if self._evaluated is None:
            counter = self._counter.finished(self._pending)
            self._evaluated = _PointDamage(counter.damage, counter.peak_amplitude, counter.peak_mean,
                                           counter.cycle_count, self._ambiguous)
        return self._evaluated

    def element_damage(self, physics) -> np.ndarray:
        """(n_elements,) largest damage of the points of each element, as a share of the critical damage."""
        damage = np.zeros(int(physics.domain.n_elements))
        points = self._evaluate(physics)
        if points is not None:
            np.maximum.at(damage, self._elements, points.damage / self.critical_damage)
        return damage

    def result(self, physics) -> dict:
        """'table' with one row: the point with the largest damage (none is damaged: the largest amplitude)."""
        points = self._evaluate(physics)
        if points is None:
            raise ResultNotSolved(f"stress fatigue '{self.name}': no stress was recorded (start_time "
                                  f'{self.start_time:.6g} s)')
        worst = int(np.argmax(points.damage))
        if not points.damage[worst] > 0.0:
            worst = int(np.argmax(points.amplitude))
        damage, amplitude, mean = (float(values[worst]) for values in points[:3])
        life = self.critical_damage * _inverse(damage)
        row = {'life': life, 'damage': damage, 'stress_amplitude': amplitude, 'mean_stress': mean,
               'reversed_amplitude': float(self.law.reversed_amplitude(amplitude, mean)),
               'cycles_counted': float(points.cycles[worst])}
        units = {**dict.fromkeys(row, '1'), 'stress_amplitude': 'Pa', 'mean_stress': 'Pa', 'reversed_amplitude': 'Pa',
                 'time_to_failure': 's', **_POSITION_UNITS}
        if self.load_ratio is None:
            row['time_to_failure'] = life * (self._time - self._first_time)
        row.update(zip('xyz', _centroid(physics, self._elements[worst])))
        warnings = stress_life_warnings(self.law, amplitude, mean, row['cycles_counted'])
        if float(points.ambiguous[worst]) > _SHEAR_SHARE * (abs(mean) + amplitude):
            warnings.append(f'the stress at this point comes near pure shear, where {self.measure} has no definite '
                            'sign: cycles may be missing or doubled; count a stress component instead')
        return _table(row, units, warnings, measure=self.measure)


def _inverse(damage) -> float:
    return math.inf if damage <= 0.0 else (0.0 if math.isinf(damage) else 1.0 / damage)


LOW_CYCLES = 1e3   # below about this life plastic strain, not the stress amplitude, decides


def stress_life_warnings(law, amplitude, mean, counted) -> list:
    """What makes a stress life at the most damaging cycle doubtful."""
    if not counted > 0.0:
        return ['the stress never changed over the recorded history: no cycle was counted']
    cycles = float(law.cycles(amplitude, mean))
    if cycles == 0.0:
        return ['the mean stress reaches the static strength of the mean-stress rule: the part fails without fatigue']
    if cycles < LOW_CYCLES:
        return [f'below about {LOW_CYCLES:g} cycles the stress-life line does not hold: the most damaging cycle alone '
                f'gives {cycles:.3g} (plastic strain decides: strain life or cycle_fatigue of a nonlinear solid)']
    return []


# ---- a recorded history ----
def history_table(times, values, law, stresses=None, start_time=0.0, critical_damage=1.0) -> dict:
    """'table' of the life of one recorded history from start_time on: a StressLife on stresses `values` [Pa], or a
    StrainLife on strains `values` with the stress history `stresses` [Pa] at the same times (None: mean stress rule
    'none'). One row; extras cycle_amplitude, cycle_mean, cycle_count, cycle_life per counted cycle."""
    times, values = np.asarray(times, dtype=np.float64), np.asarray(values, dtype=np.float64)
    kept = times >= start_time - SAME_TIME * abs(start_time)
    times, values = times[kept], values[kept]
    if times.size < 2:
        raise ResultNotSolved(f'the history holds {times.size} sample(s) from t = {start_time:.6g} s on: no cycle to '
                              'count')
    cycles = rainflow_cycles(values)
    strain_life = hasattr(law, 'fatigue_ductility_coefficient')
    if not strain_life:
        lives = law.cycles(cycles.amplitude, cycles.mean)
        mean_stress = cycles.mean
    elif stresses is None:
        if law.mean_stress != 'none':
            raise ValueError(f'the mean stress rule {law.mean_stress} needs the stress history')
        lives, mean_stress = law.cycles(cycles.amplitude), np.full(cycles.mean.shape, math.nan)
    else:
        stresses = np.asarray(stresses, dtype=np.float64)
        if stresses.shape != kept.shape:
            raise ValueError(f'the strain history has {kept.size} samples, the stress history {stresses.size}: they '
                             'must be recorded at the same times')
        ends = stresses[kept][np.stack([cycles.first, cycles.second])]
        mean_stress = ends.mean(axis=0)
        lives = law.cycles(cycles.amplitude, mean_stress, ends.max(axis=0))
    each = damage_per_cycle(lives)
    damage = float(np.sum(cycles.count * each))
    life = critical_damage * _inverse(damage)
    if cycles.amplitude.size:
        worst = int(np.argmax(each) if damage > 0.0 else np.argmax(cycles.amplitude))
        amplitude, mean, stress = (float(entry[worst]) for entry in (cycles.amplitude, cycles.mean, mean_stress))
    else:
        amplitude, mean, stress = 0.0, float(values[0]), math.nan
    unit = STRAIN_UNIT if strain_life else STRESS_UNIT
    row = {'life': life, 'damage': damage, 'amplitude': amplitude, 'mean': mean, 'mean_stress': stress,
           'cycles_counted': float(cycles.count.sum()), 'time_to_failure': life * float(times[-1] - times[0])}
    units = {**dict.fromkeys(row, '1'), 'amplitude': unit, 'mean': unit, 'mean_stress': 'Pa', 'time_to_failure': 's'}
    counted = row['cycles_counted']
    warnings = (stress_life_warnings(law, amplitude, mean, counted) if not strain_life else
                [] if counted > 0.0 else ['the strain never changed over the recorded history: no cycle was counted'])
    return _table(row, units, warnings, cycle_amplitude=cycles.amplitude, cycle_mean=cycles.mean,
                  cycle_count=cycles.count, cycle_life=np.asarray(lives))


def report_warnings(domain, name, table) -> dict:
    """`table` with its warnings also in the run log, once per feature and warning (the text up to the first ':')."""
    for text in table['warnings']:
        model_check_of(domain).warn(f"fatigue '{name}': {text}", key=('fatigue', name, text.partition(':')[0]))
    return table


def host_members(mask) -> np.ndarray:
    """(n_elements,) host bool copy of a build mask."""
    return np.asarray(to_host(mask), dtype=bool).reshape(-1)
