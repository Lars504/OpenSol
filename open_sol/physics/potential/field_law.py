"""Field laws of the potential solvers: a coefficient c that depends on the magnitude of the field, J = c(|E|) E, on a
set of elements (FieldLaw: element ids and a callable |E| -> c) and what a Newton solver needs of it (FieldLaws: values,
logarithmic slope, inverse flux law, checks). Host numpy, no mesh, no assembly: any solver with one |E| per element can
use it (the iteration: field_law_iteration.py). SteppedFieldLaws: conductivity and permittivity laws of one implicit
time step as one coefficient.

c is any callable, so its slope is a central difference in ln E: m = dln c / dln E = [ln c(E e^h) - ln c(E e^-h)] / 2 h,
h = SLOPE_STEP (exact for a power law, m = n - 1 for J ~ E^n). The flux j(E) = c E has the slope dln j / dln E = 1 + m:
a law is monotone where m > -1, and only such laws have one solution."""
from typing import Callable

import numpy as np

SLOPE_STEP = 1e-4            # h of the central difference in ln E
MONOTONE_SAMPLES = np.geomspace(1e-3, 1.5, 17)   # x the solved field: where decreases_somewhere looks
MONOTONE_ELEMENTS = 4096     # at most this many elements are sampled
_INVERSE_ITERATIONS = 80
_INVERSE_DECADES = 40.0      # the inverse law is searched this many decades below the given field
_INVERSE_TOLERANCE = 1e-10   # of ln(flux)


class FieldLaw:
    """c(|E|) of one material region: `elements` ascending int64 host mesh element ids, `evaluate(field, inputs)` ->
    c per element of the float64 |E| [V/m] per element (a number or an array; `inputs`: what set_inputs last gave, the
    other quantities the law reads, None without any), `check(values)`: raises on c outside its allowed range (called on
    solved values only), `store(values)`: hands the solved c to the material arrays; property_name: the material
    property it gives (a solver with several laws sorts by it)."""

    def __init__(self, name: str, elements, evaluate: Callable, check: Callable = None, store: Callable = None,
                 needs_inputs: bool = False, property_name: str = ''):
        elements = np.asarray(elements, dtype=np.int64)
        if elements.ndim != 1 or (np.diff(elements) <= 0).any():
            raise ValueError(f"field law '{name}': elements must be ascending mesh element ids")
        self.name = name
        self.elements = elements
        self.evaluate = evaluate
        self.check = check
        self.store = store
        self.needs_inputs = bool(needs_inputs)
        self.property_name = property_name
        self.inputs_from_state = False   # its other inputs hold state fields (a transient judges how far they lag)
        self.inputs = None

    def set_inputs(self, inputs) -> None:
        """New values of the other quantities the law reads; its solver must solve again."""
        self.inputs = inputs

    def raw_values(self, field) -> np.ndarray:
        """Float64 c per element as the law gives it (non-finite and negative values included)."""
        if self.needs_inputs and self.inputs is None:
            raise RuntimeError(f"field law '{self.name}': the other fields it reads were not transferred yet")
        with np.errstate(all='ignore'):   # a trial field may overflow the law: the caller treats inf as too large
            values = np.asarray(self.evaluate(field, self.inputs), dtype=np.float64)
        return np.broadcast_to(values, field.shape)


class FieldLaws:
    """The laws of one solver as one (disjoint element sets, `elements` ascending; every array argument and result is
    one value per entry of it). floor: smallest c used (0 at E = 0 would leave the region without any conduction)."""

    def __init__(self, laws):
        self.laws = tuple(laws)
        joined = np.concatenate([law.elements for law in self.laws])
        self.elements = np.unique(joined)
        if self.elements.size != joined.size:
            raise ValueError(f"field laws {', '.join(law.name for law in self.laws)} share elements")
        self._positions = [np.searchsorted(self.elements, law.elements) for law in self.laws]
        self.floor = 0.0

    def __len__(self) -> int:
        return self.elements.size

    def raw_values(self, field) -> np.ndarray:
        values = np.empty(self.elements.size)
        for law, positions in zip(self.laws, self._positions):
            values[positions] = law.raw_values(field[positions])
        return values

    def values(self, field) -> np.ndarray:
        """c >= floor at trial fields; a non-finite value counts as too large (inf)."""
        values = self.raw_values(field)
        return np.maximum(np.where(np.isfinite(values), values, np.inf), self.floor)

    def used_values(self, field) -> np.ndarray:
        """c >= floor at fields a system is assembled at; ValueError naming the law where it is negative or not
        finite."""
        values = self.raw_values(field)
        wrong = ~np.isfinite(values) | (values < 0.0)
        if wrong.any():
            position = int(np.flatnonzero(wrong)[0])
            raise ValueError(f'{self._law_at(position)} gives {values[position]:g} at |E| = {field[position]:.4g} V/m: '
                             'it must be finite and >= 0 for every field strength, also far above and far below the '
                             'expected one (limit it with min(...) / max(...), add a constant where it diverges at '
                             'E = 0)')
        return np.maximum(values, self.floor)

    def slope(self, field) -> np.ndarray:
        """m = dln c / dln E (0 where the law is at its floor or not finite)."""
        upper = self.values(field * np.exp(SLOPE_STEP))
        lower = self.values(field * np.exp(-SLOPE_STEP))
        with np.errstate(all='ignore'):
            slope = (np.log(upper) - np.log(lower)) / (2.0 * SLOPE_STEP)
        return np.where(np.isfinite(slope), slope, 0.0)

    def field_of_flux(self, flux, upper) -> np.ndarray:
        """The field E <= upper whose flux c(E) E is `flux` (> 0), `upper` where even its flux is not larger: Newton in
        ln E on ln(c E), kept inside a bracket by bisection (a power law takes one step)."""
        with np.errstate(all='ignore'):
            target = np.log(flux)
            high = np.log(upper)
            low = high - _INVERSE_DECADES * np.log(10.0)
            excess = np.log(self.values(upper)) + high - target
            active = excess > 0.0
            position = high.copy()
            for _ in range(_INVERSE_ITERATIONS):
                if not active.any():
                    break
                field = np.exp(position)
                excess = np.log(self.values(field)) + position - target
                slope = 1.0 + self.slope(field)
                high = np.where(active & (excess > 0.0), position, high)
                low = np.where(active & (excess <= 0.0), position, low)
                step = position - excess / slope
                inside = np.isfinite(step) & (step > low) & (step < high)
                proposal = np.where(inside, step, 0.5 * (low + high))
                done = (np.abs(excess) <= _INVERSE_TOLERANCE) | (high - low <= _INVERSE_TOLERANCE)
                active &= ~done
                position = np.where(active, proposal, position)
            return np.minimum(np.exp(position), upper)

    def field_above(self, flux, field) -> np.ndarray:
        """A field >= `field` where the law carries at least `flux` (the upper bound of field_of_flux), by decades;
        `field` itself where no field up to 30 decades above does (a law that saturates below the flux)."""
        start, field = field, np.array(field, dtype=np.float64)
        for _ in range(30):
            with np.errstate(all='ignore'):
                low = self.values(field) * field < flux
            if not low.any():
                return field
            field[low] *= 10.0
        return np.where(low, start, field)

    def check_solved(self, field, values) -> None:
        """Checks at a solution: every law's own range check; ValueError where the flux c E falls with E."""
        self.check_ranges(values)
        slope = self.slope(field)
        falling = slope <= -1.0
        if falling.any():
            position = int(np.flatnonzero(falling)[np.argmax(field[falling])])
            raise ValueError(f'{self._law_at(position)}: value x |E| decreases with |E| at the solution (|E| = '
                             f'{field[position]:.4g} V/m, slope dln(value) / dln|E| = {slope[position]:.3g} <= -1). '
                             'Such a law (negative differential conductivity) has several solutions and none is '
                             'picked; use a law whose flux rises with the field')

    def check_ranges(self, values) -> None:
        """Every law's own range check of solved values."""
        for law, positions in zip(self.laws, self._positions):
            if law.check is not None:
                law.check(values[positions])

    def decreases_somewhere(self, field) -> str:
        """Name of the first law whose flux c E falls with E somewhere between 1e-3 and 1.5 times the solved field
        (sampled), '' when none does: it can have further solutions."""
        stride = max(1, -(-self.elements.size // MONOTONE_ELEMENTS))
        flux = np.stack([self.values(field * factor) * factor for factor in MONOTONE_SAMPLES])[:, ::stride]
        falling = (flux[1:] < flux[:-1] * (1.0 - 1e-6)).any(axis=0) & (field[::stride] > 0.0)
        if not falling.any():
            return ''
        return self._law_at(int(np.flatnonzero(falling)[0]) * stride)

    def store(self, values) -> None:
        for law, positions in zip(self.laws, self._positions):
            if law.store is not None:
                law.store(values[positions])

    def _law_at(self, position) -> str:
        for law, positions in zip(self.laws, self._positions):
            index = np.searchsorted(positions, position)
            if index < positions.size and positions[index] == position:
                return f"field-dependent material value '{law.name}'"
        raise IndexError(position)


class SteppedFieldLaws(FieldLaws):
    """The conductivity laws sigma(|E|) and permittivity laws eps(|E|) of one time step as one coefficient per element
    of their union: c(E) = sigma(E) + rate eps(E) with rate = eps0 c0 / dt, the conduction and the displacement the step
    sees at once (an element may have either or both). c E rises with E wherever eps does and dt is short enough, also
    for a conductivity whose own flux falls. `conduction`, `permittivity`: the FieldLaws of each kind (None without),
    `conduction_rows`, `permittivity_rows`: their positions in `elements`."""

    def __init__(self, conduction=(), permittivity=()):
        self.conduction = FieldLaws(conduction) if conduction else None
        self.permittivity = FieldLaws(permittivity) if permittivity else None
        self.laws = (*conduction, *permittivity)
        self.elements = np.unique(np.concatenate([law.elements for law in self.laws]))
        self._positions = [np.searchsorted(self.elements, law.elements) for law in self.laws]
        none = np.zeros(0, dtype=np.int64)
        self.conduction_rows = (none if self.conduction is None
                                else np.searchsorted(self.elements, self.conduction.elements))
        self.permittivity_rows = (none if self.permittivity is None
                                  else np.searchsorted(self.elements, self.permittivity.elements))
        self.rate = 0.0
        self.floor = 0.0

    def _sum(self, conduction, permittivity) -> np.ndarray:
        values = np.zeros(self.elements.size)
        if self.conduction is not None:
            values[self.conduction_rows] = conduction
        if self.permittivity is not None:
            values[self.permittivity_rows] += self.rate * permittivity
        return values

    def _of_each(self, field, name) -> tuple:
        """The method `name` of both kinds at their own elements' fields (None without the kind)."""
        return tuple(None if laws is None else getattr(laws, name)(field[rows]) for laws, rows in (
            (self.conduction, self.conduction_rows), (self.permittivity, self.permittivity_rows)))

    def raw_values(self, field) -> np.ndarray:
        with np.errstate(all='ignore'):
            return self._sum(*self._of_each(field, 'raw_values'))

    def used_values(self, field) -> np.ndarray:
        """c >= floor; ValueError naming the law that is negative or not finite there."""
        return np.maximum(self._sum(*self._of_each(field, 'used_values')), self.floor)

    def solved_values(self, field) -> tuple:
        """(sigma >= floor per conduction row, eps per permittivity row; None without the kind) at fields a solution
        has; ValueError as used_values, also for a permittivity of 0."""
        sigma, permittivity = self._of_each(field, 'used_values')
        if permittivity is not None and not (permittivity > 0.0).all():
            position = int(np.argmin(permittivity))
            raise ValueError(f'{self.permittivity._law_at(position)} gives 0 at |E| = '
                             f'{field[self.permittivity_rows[position]]:.4g} V/m: a relative permittivity must be > 0')
        return None if sigma is None else np.maximum(sigma, self.floor), permittivity

    def falling_flux(self, field, own) -> str:
        """Text when the current an element takes up in this step falls with its field at the solution, '' else: c (1 +
        dln c / dln E) + own <= 0, own: the element's other (linear) coefficient of the step."""
        with np.errstate(all='ignore'):
            differential = self.values(field) * (1.0 + self.slope(field)) + own
        falling = differential < 0.0
        if not falling.any():
            return ''
        position = int(np.flatnonzero(falling)[np.argmax(field[falling])])
        return (f'{self._law_at(position)}: value x |E| decreases with |E| at the solution (|E| = '
                f'{field[position]:.4g} V/m) by more than the displacement current of the step holds, so the step has '
                'several solutions')
