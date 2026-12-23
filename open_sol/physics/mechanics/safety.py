"""Safety factor of a static stress state: the equivalent stress of a strength criterion (stress_measures.
equivalent_stress) against the strength of each material, evaluated in every element with its own stress and its own
strength: per material the smallest safety factor and where it occurs (the safety_factor feature), per element the
utilisation and safety-factor display fields."""
# utilisation = f / S (1: the limit is reached), safety factor = S / f = 1 / utilisation. Loads that all scale together
# scale f with them (linear solids), so the safety factor is the load multiplier to the limit; with a fixed thermal or
# initial stress, contact or plasticity it is only the ratio of the strengths to the present stress.
# Where the stress is taken (never averaged over neighbours: an average across a material interface would lower the
# peak): tensor meshes the cell centres; triangles / tetrahedra the element's own values at its P1 / P2 dof points (the
# extrapolated corner values included, so the re-entrant corners and clamped edges of linear elasticity give values that
# grow without bound under refinement); nonlinear solids the integration points. A physics gives them by
# stress_samples() -> StressSamples.
import math
from dataclasses import dataclass
from functools import partial
from typing import Callable, NamedTuple

import numpy as np

from ...core.backend import array_module_of
from ...core.constants import DTYPE
from ...core.renderer import FieldInfo
from ...core.solver_base import ResultNotSolved
from .fatigue import fatigue_fields
from .stress_measures import CRITERIA, equivalent_stress, in_slices

UTILISATION, SAFETY_FACTOR = 'strength_utilisation', 'safety_factor'
SAFETY_FIELDS = (UTILISATION, SAFETY_FACTOR)
SHOWN_SAFETY_LIMIT = 100.0   # largest value the safety_factor field shows (an unstressed element has an infinite one)
SAFETY_FIELD_INFOS = {
    UTILISATION: FieldInfo(UTILISATION, 'Strength utilisation (1 = limit)', unit='1', cmap='inferno', parity='even',
                           on_request=True),
    SAFETY_FACTOR: FieldInfo(SAFETY_FACTOR, f'Safety factor (shown up to {SHOWN_SAFETY_LIMIT:g})', unit='1',
                             cmap='viridis', parity='even', on_request=True)}
SAFETY_COLUMNS = ('material', 'safety_factor', 'utilisation', 'equivalent_stress', 'strength', 'x', 'y', 'z')
SAFETY_UNITS = ('', '1', '1', 'Pa', 'Pa', 'm', 'm', 'm')


class StressSamples(NamedTuple):
    """Stress of the solid at its sample points: stresses the components in stress_measures.stress_components order, all
    (m, q) host arrays of q points in m elements with elements their mesh indices (n_elements in all), or window arrays
    of a tensor mesh (elements None); position(flat index) -> the coordinates [m] of that sample."""
    stresses: tuple
    elements: np.ndarray | None
    position: Callable
    n_elements: int = 0


@dataclass(frozen=True)
class SafetyEntry:
    """One material of a check: its tensile (or yield) strength and its compressive strength [Pa] (None: not used)."""
    material: str
    tensile: float
    compressive: float | None = None


class SafetyCheck:
    """One safety_factor feature: the criterion, the SafetyEntry of each selected material and `members`, the int16
    number of the entry per mesh element (host) or per window cell (the domain's module), 0 = not checked."""

    def __init__(self, name, criterion, entries, members):
        if criterion not in CRITERIA:
            raise ValueError(f"safety factor '{name}': unknown criterion {criterion!r}; valid: {', '.join(CRITERIA)}")
        self.name, self.criterion, self.entries, self.members = name, criterion, tuple(entries), members
        for entry in self.entries:
            strengths = [entry.tensile] + ([entry.compressive] if criterion == 'mohr_coulomb' else [])
            if not all(value is not None and math.isfinite(value) and value > 0.0 for value in strengths):
                raise ValueError(f"safety factor '{name}': material '{entry.material}' needs finite positive strengths "
                                 f'for the criterion {criterion}, got {strengths} Pa')

    def sample_members(self, samples):
        """Entry numbers broadcast to the samples' shape."""
        if samples.elements is None:
            return self.members
        return np.broadcast_to(self.members[samples.elements][:, None], samples.stresses[0].shape)

    def utilisation(self, samples, dtype=np.float64):
        """f / S at every sample (0 where not checked), array of the stresses' module."""
        xp = array_module_of(samples.stresses[0])
        tensile = xp.asarray([1.0] + [entry.tensile for entry in self.entries])
        compressive = xp.asarray([1.0] + [entry.compressive or entry.tensile for entry in self.entries])

        def part(*arrays):
            numbers = arrays[-1].astype(np.int64)
            strength = xp.take(tensile, numbers)
            stress = equivalent_stress(self.criterion, arrays[:-1], strength, xp.take(compressive, numbers))
            return xp.where(numbers > 0, stress / strength, 0.0)
        return in_slices(part, (*samples.stresses, self.sample_members(samples)), dtype)

    def rows(self, samples) -> list:
        """SAFETY_COLUMNS rows, the material closest to its limit first; a material without a sample (void, or outside
        the window) has none."""
        utilisation, members = self.utilisation(samples), self.sample_members(samples)
        xp = array_module_of(utilisation)
        found = []
        for number, entry in enumerate(self.entries, start=1):
            own = xp.where(members == number, utilisation, -1.0)
            index = int(own.argmax()) if own.size else 0
            value = float(own.ravel()[index]) if own.size else -1.0
            if math.isnan(value):   # argmax stops at a NaN
                raise ValueError(f"safety factor '{self.name}': the stress in '{entry.material}' is not finite")
            if value < 0.0:
                continue
            position = [float(coordinate) for coordinate in samples.position(index)]
            found.append([entry.material, 1.0 / value if value > 0.0 else math.inf, value, value * entry.tensile,
                          entry.tensile] + position + [math.nan] * (3 - len(position)))
        return sorted(found, key=lambda row: -row[2])


def element_utilisation(checks, samples) -> np.ndarray:
    """Largest utilisation of every mesh element (n_elements,) over its samples and the checks; 0 outside them."""
    values = np.zeros(samples.n_elements)
    for check in checks:
        np.maximum.at(values, samples.elements, check.utilisation(samples).max(axis=1))
    return values


def window_utilisation(checks, samples):
    """Largest utilisation per window cell of a tensor mesh over the checks (float32, the domain's module)."""
    largest = None
    for check in checks:
        values = check.utilisation(samples, DTYPE)
        largest = values if largest is None else array_module_of(values).maximum(largest, values)
    return largest


def shown_field(name, utilisation):
    """The SAFETY_FIELDS array `name` from the utilisation: itself, or the safety factor limited to
    SHOWN_SAFETY_LIMIT."""
    if name == UTILISATION:
        return utilisation
    return 1.0 / array_module_of(utilisation).maximum(utilisation, 1.0 / SHOWN_SAFETY_LIMIT)


def require_solution(solved, label) -> None:
    """ResultNotSolved without a shown static solution to take point stresses of."""
    if not solved:
        raise ResultNotSolved(f'{label}: the safety factor needs the stresses of a static or time-dependent solution '
                              '(nothing is solved yet, or a stored state without its displacement is shown)')


def tensor_samples(physics, components) -> StressSamples:
    """StressSamples of a tensor-mesh solid: the window arrays of its output fields `components` (cell centres)."""
    require_solution(physics.n_solves > 0, physics.system.label())
    outputs = physics.output if hasattr(physics, 'output') else partial(getattr, physics.fields)   # 3D: on read
    stresses = tuple(outputs(name)[physics.window] for name in components)
    window, centres = physics.window, physics.domain.cell_centers()

    def position(index):
        cell = np.unravel_index(index, stresses[0].shape)
        return [centres[axis][window[axis].start + cell[axis]] for axis in range(len(cell))]
    return StressSamples(stresses, None, position)


def point_stress_samples(domain, cauchy, elements, pairs) -> StressSamples:
    """StressSamples of the (N, 3, 3) stresses of a nonlinear solid at its integration points in mesh `elements` (N,);
    pairs: the (i, j) of each component; a position is the centroid of the element."""
    centroids = domain.host_centroids()
    stresses = tuple(np.asarray(cauchy[:, i, j], dtype=np.float64)[:, None] for i, j in pairs)
    return StressSamples(stresses, elements, lambda index: centroids[elements[index]], int(domain.n_elements))


def checked_fields(physics) -> dict:
    """The result fields a renderer of `physics` lists only with their feature: SAFETY_FIELD_INFOS (safety_factor) and
    fatigue.FATIGUE_FIELD_INFOS (cycle_fatigue per element, stress_fatigue)."""
    return {**(SAFETY_FIELD_INFOS if getattr(physics, 'safety_checks', None) else {}), **fatigue_fields(physics)}


def safety_result(physics, check) -> dict:
    """'table' of one safety_factor feature on the shown state: SAFETY_COLUMNS rows, plus safety_factor (the smallest),
    utilisation, position, material and criterion."""
    rows = check.rows(physics.stress_samples())
    if not rows:
        raise ValueError(f"safety factor '{check.name}': no solid element lies in the selected materials")
    dimensions = 3 if math.isfinite(rows[0][-1]) else 2
    columns = len(SAFETY_COLUMNS) - 3 + dimensions
    worst = rows[0]
    return {'kind': 'table', 'columns': list(SAFETY_COLUMNS[:columns]), 'units': list(SAFETY_UNITS[:columns]),
            'rows': [row[:columns] for row in rows], 'criterion': check.criterion, 'material': worst[0],
            'safety_factor': worst[1], 'utilisation': worst[2], 'position': worst[5:columns]}
