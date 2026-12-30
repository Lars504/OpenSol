"""VortexCount: how many vortices a planar superfluid film holds, from the measured splittings of its waves: signal of
one quantum per wave, best weights, net number with its error. Host numpy."""
# Wave k, one counter-clockwise quantum at x: S_k(x) = SplittingResponse.pair_map [Hz]. Over the places p(x) that a
# vortex may have: mean m_k, covariance C_jk. n+ quanta one way and n- the other at independent places give
#   D_k = sum_i n_i S_k(x_i) + error:  mean N m_k, N = n+ - n-, but the covariance (n+ + n-) C: it grows with the total,
#   V = T C + diag(e^2) + diag(s^2 (N^2 m^2 + T C_kk)),   T = n+ + n-,   s: relative error of a computed signal.
# The places are the same for all waves, so C is full: waves with the same S tell nothing new. s stands for the first
# order and the mesh, each wave on its own; it also keeps V regular there: else the difference of two such waves,
# which is noise of the mesh, would count like a measurement without error.
#   w = V^-1 m / (m V^-1 m),  N = w . D,  error (m V^-1 m)^(-1/2)       (best linear unbiased estimate)
# V holds N itself, found by iteration. An unknown T is taken as |N|, at least 1.
# On an even round disk m_k = m kappa (rho_s / rho) / (2 pi^2 R^2) for m crests, whatever the shape along the radius:
# many vortices turn the film like a solid body.
#
# A pair that is split by r at rest is H = [[r / 2, j h], [-j h, -r / 2]]: with vortices sqrt(r^2 + (2 h)^2). The signal
# 2 h is taken out of a measured D by that, its errors by differences: they stay finite where D is no larger than r.
#
# Splittings are mostly known without sign. The sign against N follows from m_k where it is clear: all vortices turn one
# way and S_k has one sign everywhere, or |N m_k| >= CLEAR_SIGN sqrt(T C_kk). Other waves are left out; one wave alone
# needs no sign.
#
# Other waves b mix into a pair: h_b^2 = N^2 <h>^2 + T var h at the distance d gives them the share h_b^2 / d^2 (two
# levels: (1 - d / sqrt(d^2 + 4 h_b^2)) / 2) and pushes a level by h_b^2 / d (vortex_signal.level_shift). Far waves push
# both senses alike: there a splitting errs by no more than about that share (seen on disks with up to 60 vortices: 0.1 to
# 0.5 % at shares of 0.1 to 3 %). Near a crossing they do not: a weakly split pair beside a strongly split one can err by
# far more than all of its splitting. So each running wave of a pair is set against each one of the others, all levels
# with the splittings that the vortices give them: the difference of the pushes on both is the error of the splitting
# (random places on disks: the mean error to 20 %; one arrangement errs by up to three times that, or by about the share).
import math
from dataclasses import dataclass, replace

import numpy as np

from .vortex_signal import level_shift

CLEAR_SIGN = 2.0               # header
SAME_SIGN = 1e-3               # x the largest |S|: S below that of the other sign is noise of the mesh
NO_SIGNAL = 1e-3               # rms signal over that of the strongest wave: below it is noise of the mesh, which the
                               # weights, blind to a common factor, would count like any other
DENSITY_FLOOR = 1e-3           # x the largest density: where the least and the largest signal are looked for
BELOW_REST = 3.0               # errors that a measured splitting may lie below that at rest
SINGULAR = 1e-10               # least eigenvalue of the correlations of the errors, else two waves are one
MIXED_SHARE = 0.05             # share of other waves above which a warning follows
MIX_REACH = 5.0                # x the splittings of both: as far away other waves count
FEW = 0.1                      # rise of the squared error with one error more in the number: above it a note follows
POOR_FIT, WIDE = 0.01, 2.0     # chance of the chi^2 below which a warning follows; errors by which numbers disagree
MOST_HOLES, MOST_NAMED = 50, 4     # holes that get rows; pairs that a note names


@dataclass(frozen=True, eq=False)
class Signals:
    """Signals [Hz] of one quantum over its possible places: mean, low, high (k,), covariance (k, k) [Hz^2]."""
    mean: np.ndarray
    low: np.ndarray
    high: np.ndarray
    covariance: np.ndarray

    @classmethod
    def over(cls, values, density) -> 'Signals':
        """values (k, places), density (places,) >= 0."""
        weights = density / density.sum()
        mean = values @ weights
        apart = values - mean[:, None]
        inside = values[:, density >= DENSITY_FLOOR * density.max()]
        return cls(mean, inside.min(axis=1), inside.max(axis=1), (apart * weights) @ apart.T)

    @property
    def spread(self) -> np.ndarray:
        return np.sqrt(np.diag(self.covariance))

    @property
    def one_sign(self) -> np.ndarray:
        """(k,) bool: S has one sign everywhere."""
        noise = SAME_SIGN * np.maximum(np.abs(self.low), np.abs(self.high))
        return (self.low >= -noise) | (self.high <= noise)

    def part(self, own) -> 'Signals':
        return Signals(self.mean[own], self.low[own], self.high[own], self.covariance[np.ix_(own, own)])


@dataclass(frozen=True, eq=False)
class Estimate:
    """number +- error from weights (k,) [1/Hz]; total: vortices the scatter is for; covariances (k, k) [Hz^2] of the
    splittings: by the places of the vortices, by the measurement, by the computed signals."""
    number: float
    error: float
    total: float
    weights: np.ndarray
    places: np.ndarray
    measured: np.ndarray
    computed: np.ndarray

    def share(self, covariance) -> float:
        """Error of the number by one of the covariances."""
        return math.sqrt(max(float(self.weights @ covariance @ self.weights), 0.0))

    def chi_squared(self, splittings, mean) -> float:
        rest, covariance = splittings - self.number * mean, self.places + self.measured + self.computed
        scale = np.sqrt(np.diag(covariance))
        return float(rest / scale @ np.linalg.solve(covariance / scale / scale[:, None], rest / scale))


def best_weights(mean, covariance) -> tuple:
    """(weights (k,), error) of the best linear unbiased estimate of N in splittings N mean + errors."""
    scale = np.sqrt(np.diag(covariance))
    if not (scale > 0.0).all():
        raise ValueError('a wave without any error decides alone: give the errors of the measurement or signal_error')
    correlations, own = covariance / scale / scale[:, None], mean / scale
    if np.linalg.eigvalsh(correlations)[0] < SINGULAR:
        raise ValueError('two or more waves have the same signal from every place, so their difference would count as '
                         'known without error: give the errors of the measurement or a signal_error, or leave one out')
    solved = np.linalg.solve(correlations, own)
    known = float(own @ solved)
    if known <= 0.0:
        raise ValueError('the net number moves none of these waves (their mean signal is 0)')
    return solved / scale / known, 1.0 / math.sqrt(known)


def covariances(signals, errors, signal_error, number, total) -> tuple:
    """(by the places, by the measurement, by the computed signals) of the header, each (k, k)."""
    places = total * signals.covariance
    computed = signal_error ** 2 * (number ** 2 * signals.mean ** 2 + np.diag(places))
    return places, np.diag(errors ** 2), np.diag(computed)


def planned(signals, errors, signal_error, number, total) -> Estimate:
    """The error to expect for a net number."""
    parts = covariances(signals, errors, signal_error, number, total)
    weights, error = best_weights(signals.mean, sum(parts))
    return Estimate(number, error, total, weights, *parts)


def estimated(splittings, signals, errors, signal_error, total=None) -> Estimate:
    """N from signed splittings (k,) [Hz]; total: vortices of both senses (None: |N|, at least 1)."""
    number = 0.0
    for _ in range(200):
        size = max(abs(number), 1.0)
        found = planned(signals, errors, signal_error, size, size if total is None else total)
        value = float(found.weights @ splittings)
        if abs(value - number) <= 1e-9 * max(abs(value), 1.0):
            return replace(found, number=value)
        number = 0.5 * (number + value)
    raise ValueError('no net number fits: the best weights keep changing with it. Check the measured splittings and '
                     'which wave each belongs to')


def without_sign(sizes, signals, errors, signal_error, total=None) -> tuple:
    """(Estimate, (k,) bool waves used, (k,) signed splittings) of splittings known by their size only (header); the
    number may come out < 0, only its size counts."""
    signs = np.where(signals.mean < 0.0, -1.0, 1.0)
    used = np.ones(len(sizes), dtype=bool)
    while True:
        found = estimated((signs * sizes)[used], signals.part(used), errors[used], signal_error, total)
        size = max(abs(found.number), 1.0)
        mean, spread = np.abs(signals.mean), signals.spread
        clear = size * mean >= CLEAR_SIGN * math.sqrt(found.total) * spread
        if found.total - size < 1.0:                           # two of the other sense are the least change
            clear |= signals.one_sign
        doubtful = used & ~clear
        if (used & clear).any() or used.sum() == 1:
            keep = used & clear if (used & clear).any() else used
        else:
            keep = np.zeros(len(used), dtype=bool)
            keep[np.argmax(np.where(used, mean / np.maximum(spread, 1e-300), -1.0))] = True
        if not doubtful.any() or (keep == used).all():
            return found, used, signs * sizes
        used = keep


def rotation_part(measured, error, rest, rest_error) -> tuple:
    """(size of the splitting by the vortices, its error) of a pair split by `rest` without them (header); None: the
    measured one lies below that at rest by more than its errors."""
    size, still = abs(measured), abs(rest)
    if still - size > BELOW_REST * math.hypot(error, rest_error):
        return None

    def without(total, rest):
        return math.sqrt(max(total ** 2 - rest ** 2, 0.0))
    size = max(size, still)
    own = without(size, still)
    return own, math.hypot(without(size + error, still) - own, without(size, max(still - rest_error, 0.0)) - own)


def whole_number(number, error, least=None) -> tuple:
    """(nearest whole number, chance that it is the true one: normal errors, all numbers from `least` on alike)."""
    nearest = round(number) if least is None else max(round(number), least)
    if error <= 0.0:
        return nearest, 1.0
    reach = math.ceil(8.0 * error) + 1
    all_numbers = np.arange(nearest - reach if least is None else max(nearest - reach, least), nearest + reach + 1)
    exponents = -0.5 * ((all_numbers - number) / error) ** 2
    chances = np.exp(exponents - exponents.max())
    return nearest, float(chances[all_numbers == nearest][0] / chances.sum())


class VortexCount:
    """The table of a vortex_count feature. record: the _Splitting of the film; places(solver) -> (values(field) ->
    (places,), density (places,)); the typed values as in definition_vortex_count: measured, at_rest {wave: (splitting,
    error)}, hole_quanta {hole: quanta}, chosen [waves] or None, total or None."""

    def __init__(self, solver, name, record, places, *, measured, at_rest, hole_quanta, chosen, total, signed,
                 measurement_error, signal_error):
        self.solver, self.name, self.record, self.places = solver, name, record, places
        self.measured, self.at_rest, self.hole_quanta, self.chosen = measured, at_rest, hole_quanta, chosen
        self.total, self.signed = total, signed
        self.measurement_error, self.signal_error = float(measurement_error), float(signal_error)
        self._solved = None                    # (eigen solve, (rows, extra))

    @property
    def solved(self) -> bool:
        return self.record.solve is not None and self.record.solve is self.solver.eigen_solve

    def table(self) -> tuple:
        """(rows, further keys of the result) of the last resonance solve."""
        if self._solved is None or self._solved[0] is not self.record.solve:
            self._solved = self.record.solve, self._evaluate()
        return self._solved[1]

    def scalars(self) -> dict:
        """The net number and its error; without one (not solved, refused: the table says why) nothing."""
        if not self.solved:
            return {}
        try:
            extra = self.table()[1]
        except ValueError:
            return {}
        return {name: extra[name] for name in ('net_number', 'net_number_error') if extra.get(name) is not None}

    def _fail(self, text):
        raise ValueError(f"{self.solver.label}: vortex_count '{self.name}': {text}")

    def _waves(self) -> list:
        """The 'total' rows of the splitting table that take part."""
        waves = [row for row in self.record.rows if row[2] == 'total']
        known = [row[0] for row in waves]
        for what, typed in (('resonances', self.chosen or ()), ('measured_splittings', self.measured),
                            ('measured_at_rest', self.at_rest)):
            missing = [number for number in typed if number not in known]
            if missing:
                self._fail(f"{what} names the wave {', '.join(map(str, missing))}, but the pairs of waves found have "
                           f"the numbers {', '.join(map(str, known)) or 'none'} (resonance_at_rest, counted without "
                           'flow). Ask the study for more resonances, or correct the number')
        return [row for row in waves if self.chosen is None or row[0] in self.chosen]

    def _evaluate(self) -> tuple:
        waves, warnings, notes = self._waves(), [], list(self.record.notes)
        response = self.solver.vortices.response
        if not waves or response is None:
            return [], {'warnings': notes}
        numbers, frequencies = [row[0] for row in waves], [row[1] for row in waves]
        maps = [response.pair_map(number) for number in numbers]
        read, density = self.places(self.solver)
        signals = Signals.over(np.stack([read(field) for field in maps]), density)
        holes = np.array([[field[dof] for dof in response.flow.hole_points] for field in maps]).reshape(len(maps), -1)
        typed_rest = [self.at_rest.get(number) for number in numbers]
        rest = [(row[7], 0.0) if typed is None else typed for row, typed in zip(waves, typed_rest)]
        parts, errors = self._own_parts(waves, rest, holes)
        strength = np.sqrt(signals.mean ** 2 + signals.spread ** 2)
        heard = strength > NO_SIGNAL * strength.max()
        if not heard.any():
            self._fail('no wave feels a vortex at these places')
        given = np.array([number in self.measured for number in numbers])
        used = heard & given if self.measured else heard
        if not used.any():
            self._fail('none of the measured waves feels a vortex at these places')
        deaf = [number for number, own in zip(numbers, used < (given if self.measured else True)) if own]
        if deaf:
            notes.append(f"wave {', '.join(map(str, deaf))} feels no vortex at these places and has no weight")
        found, used, extra = self._combine(numbers, signals, parts, errors, used, holes, notes, warnings)
        size = max(abs(found.number), 1.0)
        rows, weights, splits = [], np.zeros(len(numbers)), np.where(given, np.abs(parts), size * np.abs(signals.mean))
        weights[used] = found.weights
        self._crossings(numbers, np.array(frequencies), splits, notes)
        for index, (row, still) in enumerate(zip(waves, rest)):
            mean, spread = float(signals.mean[index]), float(signals.spread[index])
            split = float(splits[index])
            mixing, off = self._mixing(response, row[0], split, size, found.total, read, density)
            taken, off = max(MIXED_SHARE, self.signal_error), max(mixing, off)
            if off > taken:
                limit = split * math.sqrt(taken / off)
                warnings.append(
                    f'wave {row[0]} at {row[1]:.6g} Hz: with a splitting of {split:.3g} Hz the vortices mix about '
                    f'{100.0 * mixing:.2g} % of other waves nearby into it, and its signal, that of the pair alone, may be '
                    f'off by about {100.0 * off:.2g} %; {100.0 * taken:g} % are reached at about {limit:.2g} Hz. Leave the '
                    'wave out by resonances, or raise signal_error to that share')
            alone = self._alone(signals, index, errors[index], found) if heard[index] else math.inf
            rows.append([row[0], row[1], None, mean, spread, float(signals.low[index]), float(signals.high[index]),
                         still[0], *(self.measured.get(row[0], (None, None))),
                         *((float(parts[index]), float(errors[index])) if given[index] else (None, None)),
                         float(weights[index]),
                         float(abs(parts[index] / mean)) if given[index] and mean and heard[index] else None,
                         alone if math.isfinite(alone) else None, mixing, *self.solver.vortices.pair_crests[row[0]]])
        for hole in range(min(holes.shape[1], MOST_HOLES)):
            rows += [[number, frequency, hole + 1, float(value), *([None] * 14)]
                     for number, frequency, value in zip(numbers, frequencies, holes[:, hole])]
        if holes.shape[1] > MOST_HOLES:
            notes.append(f'{holes.shape[1] - MOST_HOLES} more holes have no rows')
        extra.update(signal_covariance=signals.covariance.tolist(), notes=notes, warnings=warnings)
        return rows, extra

    def _own_parts(self, waves, rest, holes) -> tuple:
        """(splitting by the vortices in the film, signed as typed, its error), each (k,) [Hz]; not measured: nan and
        measurement_error."""
        parts, errors = np.full(len(waves), math.nan), np.full(len(waves), self.measurement_error)
        if any(not 1 <= hole <= holes.shape[1] for hole in self.hole_quanta):
            self._fail(f'hole_quanta names a hole that is not there: the film has {holes.shape[1]}, counted as in the '
                       'rows of this table')
        for index, (row, (still, still_error)) in enumerate(zip(waves, rest)):
            if row[0] not in self.measured:
                continue
            value, error = self.measured[row[0]]
            found = rotation_part(value, error, still, still_error)
            if found is None:
                source, remedy = ('as typed', '') if row[0] in self.at_rest else (
                    'in this model', ', or type the splitting measured without vortices in measured_at_rest (a coarse '
                                     'mesh, too, splits the waves of a round film a little)')
                self._fail(f'the splitting {abs(value):.6g} Hz measured for wave {row[0]} is smaller than '
                           f'{still:.6g} Hz, its splitting without vortices {source}, and vortices only add to that. '
                           f'Check the number of the wave and the errors{remedy}')
            parts[index], errors[index] = math.copysign(found[0], value), found[1]
            parts[index] -= sum(quanta * holes[index, hole - 1] for hole, quanta in self.hole_quanta.items())
        return parts, errors

    def _alone(self, signals, index, error, found) -> float:
        """Error of the net number by one wave."""
        try:
            return planned(signals.part([index]), np.array([error]), self.signal_error, max(abs(found.number), 1.0),
                           found.total).error
        except ValueError:                                     # no mean signal, or no error at all
            return 0.0 if signals.mean[index] else math.inf

    def _combine(self, numbers, signals, parts, errors, used, holes, notes, warnings) -> tuple:
        """(Estimate, (k,) bool waves with a weight, further keys) of all waves together."""
        own = signals.part(used)
        try:
            if not self.measured:
                size = 1.0 if self.total is None else self.total
                found = planned(own, errors[used], self.signal_error, size, size)
            elif self.signed:
                found = estimated(parts[used], own, errors[used], self.signal_error, self.total)
            else:
                found, kept, _ = without_sign(np.abs(parts[used]), own, errors[used], self.signal_error, self.total)
                doubtful = np.flatnonzero(used)[~kept]
                used = used.copy()
                used[doubtful] = False
                if len(doubtful):
                    notes.append(f"wave {', '.join(str(numbers[index]) for index in doubtful)} has no weight: from "
                                 'vortices at these places its splitting may have either sign against the others, and '
                                 'the typed ones have none (type signed ones if you know them)')
        except ValueError as error:
            self._fail(str(error))
        still = np.diag(found.measured + found.computed)
        known = float((signals.mean[used] ** 2 / still).sum()) if still.all() else math.inf
        extra = {'net_number': None, 'net_number_error': found.error, 'error_by_places': found.share(found.places),
                 'error_by_measurement': found.share(found.measured), 'error_by_signals': found.share(found.computed),
                 'error_at_known_places': 1.0 / math.sqrt(known) if known else None, 'total_number': found.total}
        counts = found.weights @ holes[used]
        if holes.shape[1] and not self.hole_quanta:
            notes.append('a quantum around a hole splits the waves too. The number is that of vortices in the film; '
                         + ', '.join(f'one around hole {hole + 1} adds {value:.2g}'
                                     for hole, value in enumerate(counts[:3]))
                         + (' ..' if len(counts) > 3 else '')
                         + '. Type hole_quanta if you know them')
        if not self.measured:
            notes.insert(0, f"plan: {found.total:.3g} {'vortex' if found.total == 1.0 else 'vortices of one sense'} at "
                            f'such places would be counted to +- '
                            f'{found.error:.2g} (unknown places {extra["error_by_places"]:.2g}, measurement '
                            f'{extra["error_by_measurement"]:.2g}); type measured_splittings for the number, '
                            'total_number to plan for more vortices')
            return found, used, extra
        return found, used, {**extra, **self._judge(found, used, own if self.signed else signals.part(used),
                                                    parts[used], signals, notes, warnings)}

    def _judge(self, found, used, own, parts, signals, notes, warnings) -> dict:
        """The net number, the whole number next to it and whether the splittings fit together."""
        from scipy.special import gammaincc
        splittings = parts if self.signed else np.where(own.mean < 0.0, -1.0, 1.0) * np.abs(parts)
        number = found.number if self.signed else abs(found.number)
        nearest, chance = whole_number(number, found.error, None if self.signed else 0)
        chi, freedom = found.chi_squared(splittings, own.mean), int(used.sum()) - 1
        fits = float(gammaincc(0.5 * freedom, 0.5 * chi)) if freedom else None
        sense = (' (> 0: counter-clockwise, by the signs you typed)' if self.signed else
                 ' (its size only: the splittings were read as typed without sign, so nobody knows the sense)')
        assumed = (f'taken: all vortices turn the same way, {found.total:.3g} in all. If some may turn the other way '
                   'the error is larger: type total_number, the vortices of both senses or the most there can be'
                   if self.total is None else f'with {found.total:.3g} vortices of both senses in all, as typed')
        notes.insert(0, f'net number {number:.3g} +- {found.error:.2g}{sense}; nearest whole number {nearest}, right '
                        f"with a chance of {f'{100.0 * chance:.0f}' if chance < 0.99 else 'more than 99'} %; {assumed}")
        if self.total is None and found.share(found.places) ** 2 > FEW * found.total * found.error:
            # The scatter is for the number found, not the true one: right on average, too small where that is low
            notes.insert(1, 'with so few vortices a net number that is far off is mostly too small, and its error is '
                            'then too small as well: expect rather more vortices than the error allows, not fewer')
        if self.total is not None and abs(found.number) - self.total > WIDE * found.error:
            warnings.append(f'the net number {number:.3g} +- {found.error:.2g} is larger than total_number '
                            f'{self.total:.3g}, the vortices of both senses: raise total_number')
        if fits is not None and fits < POOR_FIT:
            warnings.append(f'the measured splittings do not fit together: chi^2 = {chi:.3g} for {freedom} degrees of '
                            f'freedom, chance {fits:.1g}. Do not trust the net number before you checked which wave '
                            'each splitting belongs to, their errors, where the vortices may sit, and whether vortices '
                            'of both senses are there (total_number)')
        return {'net_number': number, 'whole_number': nearest, 'whole_number_chance': chance,
                'chi_squared': chi if freedom else None, 'degrees_of_freedom': freedom, 'chi_squared_chance': fits}

    def _crossings(self, numbers, frequencies, splits, notes) -> None:
        """A note on neighbouring pairs whose lines change places."""
        order, found = np.argsort(frequencies), []
        for first, second in zip(order, order[1:]):
            if 0.5 * (splits[first] + splits[second]) > frequencies[second] - frequencies[first]:
                found.append(f'{numbers[first]} and {numbers[second]} '
                             f'({frequencies[second] - frequencies[first]:.3g} Hz apart)')
        if found:
            notes.append(f"with these splittings lines of the waves {', '.join(found[:MOST_NAMED])}"
                         f"{', ..' if len(found) > MOST_NAMED else ''} pass each other: make sure which line belongs "
                         'to which wave')

    def _mixing(self, response, wave, splitting, number, total, read, density) -> tuple:
        """(share of other waves in a pair, by how much of itself they change its splitting) (header)."""
        weights = density / density.sum()
        halves = {own: math.pi * number * float(read(response.pair_map(own)) @ weights) for own, *_ in response.pairs}
        half = math.copysign(math.pi * splitting, halves[wave])                  # of the counter-clockwise wave
        halves[None] = 0.0                                                       # a wave without a partner
        shares, pushes = np.zeros(2), np.zeros(2)
        for other, distance, couplings in response.neighbours(
                wave, lambda own: MIX_REACH * 2.0 * (abs(half) + abs(halves[own]))):
            for index, (own, fields) in enumerate(zip((half, -half), couplings)):
                for there, parts in zip((halves[other], -halves[other]), fields):
                    values = np.stack([read(part) for part in np.atleast_2d(parts)])
                    mean, square = values @ weights, values ** 2 @ weights
                    coupling = float((number ** 2 * mean ** 2 + total * (square - mean ** 2)).sum())
                    apart = own - distance - there
                    pushes[index] += level_shift(apart, coupling)
                    if coupling > 0.0:
                        shares[index] += 0.5 * (1.0 - abs(apart) / math.sqrt(apart ** 2 + 4.0 * coupling))
        return float(shares.mean()), abs(float(pushes[0] - pushes[1])) / (2.0 * abs(half)) if half else 0.0
