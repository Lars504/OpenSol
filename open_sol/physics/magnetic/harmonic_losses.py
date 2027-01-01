"""Losses of periodic winding currents in a linear magnetic model (HarmonicLosses; numpy only): the currents' Fourier
orders k f drive the time-harmonic solver one by one, the time averages of different orders add up. Few orders are
solved; the others are interpolated between them with a bound on the error.

The bound. A linear passive conductor arrangement (eddy currents, complex permeability, skin and proximity models,
parallel paths) is a network of resistors and inductors: seen from its terminals, the loss at fixed currents is
R(x) = R_0 + sum_i K_i x / (x + p_i^2) in x = omega^2 with K_i >= 0, so it rises with x and is concave in x. Between two
solved orders it therefore lies above their chord, below the higher value and below the secants through the pairs on
either side; above the highest solved order between its value and the secant through the last two. Direct current
(x = 0) is exact without a solve. The estimate is the power law between the neighbours, kept within the bounds;
max_solves and the tolerance on the sum of the distances to the bounds decide the number of solves.

An interpolated order k takes the loss distribution (1 - w) F(a) + w F(b) of its neighbours a < k < b, w such that the
total meets the estimate; above the highest order that one's, scaled.

Core loss (core_loss.py) is no sum over orders: B(t) at every point of a core_loss region is put together from the
orders' flux phasors (interpolated linearly in log k) and the loss model integrated along it. Direct currents
leave its swing and rate unchanged: the influence of a bias on the material is not in the model."""
import math

import numpy as np

from .core_loss import CORE_LOSS_COMPONENTS, EXCESS_POWER, _DIRECTIONS, _diameter, waveform_densities
from .windings import Connection, common_mirror_factor, loss_objects

HIGHEST_ORDER = 1024        # Fourier orders of a current curve
EXPRESSION_SAMPLES = 8192   # points of a current expression over its period (FFT)
TIME_SAMPLES = 512          # times of B(t) over the period for the core loss, besides the corners of the currents
MAX_CORNERS = 512           # corner times added to them
CORE_CHUNK = 256            # points whose B(t) is held at once
BOUND_SLACK = 5e-3          # a solved loss this far outside its bounds (relative) contradicts the model: warning
LISTED_SHARE = 1e-3         # the result lists the orders that hold all but this share of the loss


def loss_bounds(solved, losses, order, above) -> tuple:
    """(lower, estimate, upper) loss of each unsolved order (k,) from the solved ones (s,) ascending, 0 first: losses
    (s, k) the loss the order's currents have at each of them; above (k,): index of the next higher solved order (s:
    none). The bounds of the module docstring."""
    columns = np.arange(order.size)
    last = solved.size - 1
    x, grid = order.astype(np.float64) ** 2, solved.astype(np.float64) ** 2
    slopes = np.diff(losses, axis=0) / np.diff(grid)[:, None]
    below, right = above - 1, np.minimum(above, last)
    inner = above <= last
    f_below, f_right = losses[below, columns], losses[right, columns]
    upper = np.where(inner, f_right, np.inf)
    before = below >= 1
    upper = np.minimum(upper, np.where(before, f_below + slopes[np.maximum(below - 1, 0), columns] * (x - grid[below]),
                                       np.inf))
    behind = above < last
    upper = np.minimum(upper, np.where(behind, f_right + slopes[np.minimum(above, last - 1), columns]
                                       * (x - grid[right]), np.inf))
    span = np.where(inner, grid[right] - grid[below], 1.0)
    lower = np.where(inner, f_below + (f_right - f_below) * (x - grid[below]) / span, f_below)
    upper = np.maximum(upper, lower)
    k, a = order.astype(np.float64), np.maximum(solved[below], 1).astype(np.float64)
    b = np.maximum(solved[right], 1).astype(np.float64)
    share = np.where(inner, np.log(k / a) / np.where(inner, np.log(b / a), 1.0), 0.0)
    positive = (f_below > 0.0) & (f_right > 0.0)
    between = np.where(positive, np.where(positive, f_below, 1.0) ** (1.0 - share)
                       * np.where(positive, f_right, 1.0) ** share, lower)
    estimate = np.clip(np.where(inner, between, f_below * np.sqrt(k / a)), lower, upper)
    return lower, estimate, upper


def weighted_median(order, weights) -> int:
    """The order at which half of the weights are reached."""
    total = np.cumsum(weights)
    return int(order[np.searchsorted(total, 0.5 * total[-1])])


class _SolvedOrder:
    """What one solved order leaves, per ampere of each driven winding (m): fields, the drawn loss forms of the
    heated items (items, m, m), ohmic and magnetic, and of the layers' heated elements, the forms per object
    (objects, m, m) of the whole model, and the flux phasors at the core_loss points (m, points, 2)."""

    def __init__(self, fields, ohmic, magnetic, surface_heat, objects, flux):
        self.fields, self.ohmic, self.magnetic, self.surface_heat = fields, ohmic, magnetic, surface_heat
        self.objects, self.flux = objects, flux


class HarmonicLosses:
    """The harmonic_losses feature of an AC solver: run(solver) solves the orders and leaves the solver's operator at
    the fundamental (the period is 1 / its frequency), publish(solver) writes the period means over the loss fields
    of the published fundamental; outcome: the result's numbers of the last run."""

    def __init__(self, name, tolerance, max_solves):
        self.name = name
        self.tolerance = float(tolerance)
        self.max_solves = int(max_solves)
        self.outcome = None
        self._kept_orders = (1,)   # of the last run: the next pass (a changed temperature) starts with them
        self._summed = None

    # --- the solves -------------------------------------------------------------------------------------------------
    def run(self, solver) -> None:
        fundamental = solver.frequency
        solver.build_operator()
        solver.check_winding_sources(f"harmonic_losses '{self.name}'")
        names = [coil.name for coil in solver.coils]
        every = Connection(solver.windings, names)
        driven = [winding for winding in solver.windings if winding.spectrum is not None]
        if not driven:
            raise ValueError(f"{solver._label()}: harmonic_losses '{self.name}' needs a winding with a current curve")
        # open windings take part only when currents can circulate between their parallel paths
        taking = driven + [winding for winding in solver.windings
                           if winding.spectrum is None and len(winding.paths) > 1]
        self._connection = Connection(taking, names)
        if any(len(winding.paths) > 1 for winding in taking):
            common_mirror_factor(solver, f"harmonic_losses '{self.name}', parallel paths")
        self._driven = len(driven)
        currents = np.array([winding.spectrum for winding in driven]).T   # (orders, windings), peak phasors
        currents[0] *= math.sqrt(2.0)   # a mean I_0 loses R I_0^2 = (1/2) R (sqrt 2 I_0)^2
        amplitude = np.abs(currents).max(axis=1)
        carried = np.flatnonzero(amplitude > 1e-12 * amplitude.max(initial=0.0))
        items = solver.loss_items()
        objects = loss_objects(solver, solver.loss_regions)
        self._items, self._labels, self._core = items, objects, None
        records = {}
        try:
            records[0] = self._steady(solver, bool(0 in carried))
            for order in self._kept_orders:
                records[order] = self._solve(solver, order, fundamental)
            warnings = self._refine(solver, fundamental, records, currents, carried)
        finally:
            solver.set_frequency(fundamental)
        solver.build_operator()
        solver.show_fields(records[1].fields.combined(currents[1][:, None]))
        self._kept_orders = tuple(order for order in records if order > 0)
        self._sum_up(solver, fundamental, records, currents, carried, driven, every.open_coils, warnings)

    def _steady(self, solver, carried) -> _SolvedOrder:
        """Order 0: the currents divide by resistance (without any resistance: no loss)."""
        fields = solver.driven_fields(self._connection.patterns, steady=True)
        try:
            shared, _ = self._connection.reduce(self._connection.patterns @ solver.coil_voltages(fields).T)
        except ValueError:
            if carried:
                raise
            shared = np.zeros((self._connection.owner.size, len(self._connection.names)))
        return self._record(solver, fields.combined(shared[:, :self._driven]))

    def _solve(self, solver, order, fundamental) -> _SolvedOrder:
        solver.set_frequency(order * fundamental)
        solver.build_operator()
        fields = solver.driven_fields(self._connection.patterns)
        shared, _ = self._connection.reduce(self._connection.patterns @ solver.coil_voltages(fields).T)
        return self._record(solver, fields.combined(shared[:, :self._driven]))

    def _record(self, solver, fields) -> _SolvedOrder:
        labels = np.full(solver.n_loss_items, -1, dtype=np.int64)
        labels[self._items] = np.arange(self._items.size)
        ohmic, magnetic = solver.loss_forms(fields, labels, self._items.size)
        owners = self._labels.labels[self._items]
        objects = np.zeros((len(self._labels.names) + 1, *ohmic.shape[1:]), dtype=np.complex128)   # last: no object
        np.add.at(objects, owners, ohmic + magnetic)
        layers = solver.surface_loss_forms(fields) if not fields.steady else {
            name: np.zeros(ohmic.shape[1:]) for name in solver.lossy_layer_names()}
        objects = solver.window_mirror_factor * np.concatenate([objects, *(form[None] for form in layers.values())])
        self._names = [*self._labels.names, 'other', *layers]
        return _SolvedOrder(fields, ohmic, magnetic, solver.surface_heat_forms(fields, solver.surface_heat_items()),
                            objects, None if fields.steady else solver.core_point_flux(fields))

    def _refine(self, solver, fundamental, records, currents, carried) -> list:
        """Solve further orders until the loss (and the core loss) of the unsolved ones is known to the tolerance."""
        warnings = []
        expected = None
        while True:
            solved, weights, loss, error, above = self._weights(records, currents, carried)
            if expected is not None:   # the last solve against the bounds it had
                order, low, high = expected
                value = float(loss[np.flatnonzero(carried == order)[0]])
                if not low * (1.0 - BOUND_SLACK) <= value <= high * (1.0 + BOUND_SLACK):
                    warnings.append(f'the loss of order {order} lies outside the range that the solved orders left '
                                    f'for it ({value:.4g}, expected {low:.4g} to {high:.4g}): the interpolated orders '
                                    'are less certain than the stated bound')
            total, missing = float(loss.sum()), float(error.sum())
            spare = len(solved) - 1 < self.max_solves
            if missing > self.tolerance * total:
                if not spare:
                    warnings.append(f'max_solves {self.max_solves} leaves up to {100.0 * missing / total:.2g} % of the '
                                    f'loss uncertain, above the tolerance of {100.0 * self.tolerance:.2g} %: raise it')
                    break
                worst = int(np.argmax(np.bincount(above, weights=error)))
                group = above == worst
                order = weighted_median(carried[group], error[group])
                column = int(np.flatnonzero(carried == order)[0])
                low, high = self._interval(records, currents, order)
                expected = (order, low, high) if column >= 0 else None
                records[order] = self._solve(solver, order, fundamental)
                continue
            expected = None
            order = self._core_loss(solver, fundamental, records, currents, carried, solved, above, spare, warnings)
            if order is None:
                break
            records[order] = self._solve(solver, order, fundamental)
        self._error = missing
        upper = carried > HIGHEST_ORDER // 2
        if loss[upper].sum() > self.tolerance * total:
            warnings.append(f'the orders {HIGHEST_ORDER // 2 + 1} to {HIGHEST_ORDER} still carry '
                            f'{100.0 * loss[upper].sum() / total:.2g} % of the loss and the ones above are missing: '
                            'the current jumps. Give its edges their real duration')
        return warnings

    def _total_loss(self, records, currents, orders) -> tuple:
        """(solved orders ascending, (solved, orders) loss of the currents of `orders` with each solved order's
        forms)."""
        solved = np.array(sorted(records))
        forms = np.array([records[order].objects.sum(axis=0) for order in solved])
        chosen = currents[orders]
        return solved, np.maximum(0.5 * np.einsum('ka,sab,kb->sk', chosen.conj(), forms, chosen, optimize=True).real,
                                  0.0)

    def _interval(self, records, currents, order) -> tuple:
        solved, losses = self._total_loss(records, currents, [order])
        lower, _, upper = loss_bounds(solved, losses, np.array([order]), np.searchsorted(solved, [order]))
        return float(lower[0]), float(upper[0])

    def _weights(self, records, currents, carried) -> tuple:
        """(solved orders, (solved, carried) weights with which each order takes the solved ones' forms, its loss, the
        distance to its bounds, the index of the next higher solved order)."""
        solved, losses = self._total_loss(records, currents, carried)
        above = np.searchsorted(solved, carried)
        columns = np.arange(carried.size)
        known = (above < solved.size) & (solved[np.minimum(above, solved.size - 1)] == carried)
        weights = np.zeros((solved.size, carried.size))
        weights[above[known], columns[known]] = 1.0
        loss = np.zeros(carried.size)
        loss[known] = losses[above[known], columns[known]]
        error = np.zeros(carried.size)
        rest = np.flatnonzero(~known)
        if rest.size:
            lower, estimate, upper = loss_bounds(solved, losses[:, rest], carried[rest], above[rest])
            loss[rest] = estimate
            error[rest] = np.maximum(estimate - lower, upper - estimate)
            below = above[rest] - 1
            f_below = losses[below, rest]
            inner = above[rest] < solved.size
            f_above = losses[np.minimum(above[rest], solved.size - 1), rest]
            rise = f_above - f_below
            share = np.where(inner & (rise > 0.0), (estimate - f_below) / np.where(rise > 0.0, rise, 1.0), 0.0)
            scale = np.where(inner | (f_below <= 0.0), 1.0, estimate / np.where(f_below > 0.0, f_below, 1.0))
            weights[below, rest] = (1.0 - share) * scale
            weights[above[rest][inner], rest[inner]] = share[inner]
        return solved, weights, loss, error, above

    # --- core loss --------------------------------------------------------------------------------------------------
    def _core_loss(self, solver, fundamental, records, currents, carried, solved, above, spare, warnings):
        """Core loss of the currents' B(t) into self._core; the order to solve next when the interpolation between the
        solved ones shifts it by more than the tolerance, else None."""
        self._core = None
        core = solver._core_losses
        if not core:
            return None
        orders = carried[carried > 0]
        above = above[carried > 0]
        field = solved[solved > 0]
        linear = np.zeros((field.size, orders.size))
        nearest = np.zeros_like(linear)
        columns = np.arange(orders.size)
        upper = above - 1   # into field
        exact = (upper < field.size) & (field[np.minimum(upper, field.size - 1)] == orders)
        lower = np.where(exact, upper, upper - 1)
        inner = ~exact & (upper < field.size)
        right = np.where(inner, upper, lower)
        share = np.where(inner, np.log(orders / field[lower]) / np.where(inner, np.log(field[right] / field[lower]),
                                                                         1.0), 0.0)
        np.add.at(linear, (lower, columns), 1.0 - share)
        np.add.at(linear, (right, columns), share)
        outer = ~exact & ~inner
        # the nearer end of the interval; above the highest order the one before it
        other = np.where(outer, np.maximum(lower - 1, 0), np.where(share > 0.5, right, lower))
        nearest[np.where(exact, lower, other), columns] = 1.0
        flux = np.array([records[order].flux for order in field])   # (solved, m, points, 2)
        corners = np.unique(np.concatenate([np.asarray(winding.corners, dtype=np.float64).ravel()
                                            for winding in solver.windings]))
        corners = corners[(corners > 0.0) & (corners < 1.0)]
        if corners.size > MAX_CORNERS:
            corners = corners[np.linspace(0, corners.size - 1, MAX_CORNERS).astype(np.int64)]
        times = np.unique(np.concatenate([np.arange(TIME_SAMPLES) / TIME_SAMPLES, corners]))
        turn = np.exp(2j * math.pi * np.outer(orders, times))
        points, weights = solver.core_points()
        result = self._waveform_loss(core, points, flux, linear, currents[orders], turn, times, 1.0 / fundamental)
        totals = [density @ weights for density in result]
        if not exact.all() and field.size > 1:
            rough = self._waveform_loss(core, points, flux, nearest, currents[orders], turn, times, 1.0 / fundamental)
            shift = float(np.abs(sum(rough) - sum(result)) @ weights)
            if shift > self.tolerance * sum(totals):
                if spare:
                    step = np.sqrt(np.sum(np.abs(np.diff(flux, axis=0)) ** 2, axis=(1, 2, 3)))
                    interval = np.clip(np.where(outer, field.size - 2, lower), 0, field.size - 2)
                    weight = np.where(exact, 0.0, orders * np.abs(currents[orders]).max(axis=1) * step[interval])
                    worst = np.argmax(np.bincount(np.where(outer, field.size - 1, interval), weights=weight))
                    group = np.where(outer, field.size - 1, interval) == worst
                    return weighted_median(orders[group], weight[group])
                warnings.append(f'max_solves {self.max_solves} leaves the core loss uncertain by up to '
                                f'{100.0 * shift / sum(totals):.2g} %, above the tolerance: raise it')
        self._core = (points, weights, result)
        return None

    def _waveform_loss(self, core, points, flux, interpolation, currents, turn, times, period) -> tuple:
        """(hysteresis, classical, excess) [W/m^3] per core point from B(t) = Re sum_s flux_s drive_s(t)."""
        # drive (solved, m, times) = sum_k interpolation_sk I_k exp(j k omega t)
        drive = np.einsum('sk,km,kt->smt', interpolation, currents, turn, optimize=True)
        modes = drive.reshape(-1, times.size)
        phasors = flux.reshape(modes.shape[0], *flux.shape[2:])
        step = np.diff(np.append(times, 1.0 + times[0]))
        parameters = core.parameter_arrays(points)
        angles = np.arange(_DIRECTIONS) * (math.pi / _DIRECTIONS)
        directions = np.stack([np.cos(angles), np.sin(angles)])
        densities = np.zeros((len(CORE_LOSS_COMPONENTS), points.size))
        for start in range(0, points.size, CORE_CHUNK):
            part = slice(start, start + CORE_CHUNK)
            local = phasors[:, part]                                            # (modes, p, 2)
            shape = (local.shape[1], 2, times.size)
            field = ((local.real.reshape(len(modes), -1).T @ modes.real)
                     - (local.imag.reshape(len(modes), -1).T @ modes.imag)).reshape(shape)
            change = np.diff(field, axis=-1, append=field[..., :1])
            rate = np.sqrt(np.einsum('pct,pct->pt', change, change)) / (step * period)
            p = {key: value[part] for key, value in parameters.items()}
            spans = np.einsum('pct,cd->pdt', field, directions, optimize=True)
            swing = _diameter(spans.max(axis=-1) - spans.min(axis=-1))
            densities[:, part] = waveform_densities(
                p, swing, (rate ** p['alpha'][:, None]) @ step, (rate ** 2) @ step,
                (rate ** EXCESS_POWER) @ step if (p['k_e'] > 0.0).any() else np.zeros(shape[0]), period)
        return tuple(densities)

    # --- results ----------------------------------------------------------------------------------------------------
    def _sum_up(self, solver, fundamental, records, currents, carried, driven, open_coils, warnings) -> None:
        solved, weights, loss, _, _ = self._weights(records, currents, carried)
        chosen = currents[carried]
        forms = np.array([records[order].objects for order in solved])   # (solved, objects, m, m)
        per_object = 0.5 * np.einsum('sk,ka,soab,kb->ko', weights, chosen.conj(), forms, chosen, optimize=True).real
        mixed = np.einsum('sk,ka,kb->sab', weights, chosen.conj(), chosen, optimize=True)

        def summed(name):   # (1/2) Re sum_ab F_ab conj(I_a) I_b over the orders, per item
            return 0.5 * sum(np.einsum('iab,ab->i', getattr(records[order], name), mixed[row]).real
                             for row, order in enumerate(solved))
        eddy, magnetic, surface = summed('ohmic'), summed('magnetic'), summed('surface_heat')
        factor = solver.window_mirror_factor
        core_total = 0.0
        self._summed = {'ohmic': eddy, 'magnetic': magnetic, 'surface': surface, 'core': None}
        if self._core is not None:
            points, point_weights, densities = self._core
            integrals = [np.bincount(points, weights=density * point_weights, minlength=solver.n_loss_items)
                         for density in densities]
            self._summed['core'] = integrals
            core_total = factor * float(sum(integral.sum() for integral in integrals))
        kept = [column for column, name in enumerate(self._names)
                if per_object[:, column].any() or name in {coil.name for coil in solver.coils}]
        names = [self._names[column] for column in kept]
        ranking = np.argsort(-loss)
        total = float(loss.sum())
        enough = np.searchsorted(np.cumsum(loss[ranking]), (1.0 - LISTED_SHARE) * total) + 1
        listed = np.unique(np.concatenate([ranking[:enough], np.flatnonzero(np.isin(carried, solved))]))
        peaks = np.array([winding.spectrum for winding in driven])
        self.outcome = {
            'names': names, 'orders': carried[listed].tolist(),
            'frequencies': (carried[listed] * fundamental).tolist(),
            'solved': [bool(order in records) for order in carried[listed]],
            'losses': loss[listed].tolist(), 'object_losses': per_object[listed][:, kept].tolist(),
            'object_totals': dict(zip(names, per_object[:, kept].sum(axis=0).tolist())),
            'unlisted_loss': total - float(loss[listed].sum()), 'field_loss': total, 'core_loss': core_total,
            'total_loss': total + core_total, 'error_bound': self._error,
            'solved_orders': [int(order) for order in solved if order > 0],
            'eddy_loss': factor * float(eddy.sum()), 'magnetic_loss': factor * float(magnetic.sum()),
            'layer_losses': {name: float(per_object[:, self._names.index(name)].sum())
                             for name in solver.lossy_layer_names()},
            'rms_currents': {winding.name: math.sqrt(spectrum[0].real ** 2 + 0.5 * float(np.sum(np.abs(
                spectrum[1:]) ** 2))) for winding, spectrum in zip(driven, peaks)},
            'mean_currents': {winding.name: float(spectrum[0].real) for winding, spectrum in zip(driven, peaks)},
            'open_coils': list(open_coils), 'warnings': warnings}

    def publish(self, solver) -> None:
        """The period means over the loss fields of the fundamental just published."""
        solver.publish_losses(self._items, self._summed['ohmic'], self._summed['magnetic'],
                              solver.surface_heat_items(), self._summed['surface'], self._summed['core'])

    def scalars(self, coils) -> dict:
        """eddy_loss, magnetic_loss, the layers' <name>_loss of the period, <feature>_loss (with the core loss) and
        <feature>_<coil>_loss."""
        outcome = self.outcome
        if outcome is None:
            return {}
        values = {'eddy_loss': outcome['eddy_loss'], 'magnetic_loss': outcome['magnetic_loss']}
        values.update({f'{name}_loss': loss for name, loss in outcome['layer_losses'].items()})
        values[f'{self.name}_loss'] = outcome['total_loss']
        values.update({f'{self.name}_{coil.name}_loss': outcome['object_totals'][coil.name] for coil in coils})
        return values
