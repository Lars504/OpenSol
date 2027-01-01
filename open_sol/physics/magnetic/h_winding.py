"""Windings of magnetic_fields_h_transient ('winding' feature) and the per-step record of its transport conductors.

A winding is drawn as blocks (domain objects); every block holds turns_x x turns_y equal cells, each one turn of a
series winding. It is homogenised: no tape, insulation or gap is meshed. J (the field, the unknown curl H) is the mean
over the cell, and a cell of conductor share fill = conductor area / cell area conducts as fill x the conductor: J_c ->
fill f_k J_c (f_k the turn's own factor), rho_n -> rho_n / fill, 1 / sigma_dc -> 1 / (fill sigma_dc), so |J| / J_c,
E, the loss per length and the resistance of a turn are those of the real conductor. What it does not resolve: fields
and currents inside one tape's thickness, and the gaps' own stray field at the scale of the pitch.

Each turn is one constraint C_k . h = I on the circulation around its cell, a h_formulation.TransportConductor with the
share of every element in the cell (turn_cells: exact areas, so turns need not follow the mesh): the turns' columns
share edges, multipliers follow from the least squares over all of them. Turns finer than the elements are linearly
dependent: an error (check_resolved).
TurnWinding bundles the turns: one current (or the circuit's: one port whose column is the sum over the turns), the sum
of their voltages, losses and energies."""
import math
from array import array
from dataclasses import dataclass, field

import numpy as np

from .superconductor import cycle_energies

TURN_RANK_LIMIT = 1e-6   # smallest eigenvalue of the turns' normalised Gram matrix (independent constraints)
TURN_COLUMNS = (('turn', ''), ('domain', ''), ('i', ''), ('j', ''), ('x', 'm'), ('y', 'm'), ('current', 'A'),
                ('voltage', 'V'), ('loss', 'W'), ('energy', 'J'), ('J_ratio', '1'), ('J_ratio_max', '1'))


class StepRecord:
    """Every accepted step of a transport conductor or winding as flat float64 arrays (40 B per step): its end time,
    drawn current [A], voltage [V], loss [W] and cumulative energy [J] (per depth, as the conductor holds them)."""
    NAMES = ('times', 'currents', 'voltages', 'losses', 'energies')

    def __init__(self, columns=None):
        for name, values in zip(self.NAMES, columns or [()] * len(self.NAMES)):
            setattr(self, name, array('d', values))

    def append(self, *values) -> None:
        for name, value in zip(self.NAMES, values, strict=True):
            getattr(self, name).append(value)

    def copy(self) -> 'StepRecord':
        return StepRecord([getattr(self, name) for name in self.NAMES])

    def cycle_loss(self, period) -> float:
        return float(cycle_energies(self.times[-1:], self.times, self.energies, period)[0]) if self.times else 0.0

    def rows(self, name, joined, scale, period) -> list:
        """Table rows [name, current, voltage, loss, cycle_loss, time, energy]: joined x the drawn current, losses and
        energies x scale."""
        cycle = cycle_energies(self.times, self.times, self.energies, period)
        columns = (joined * np.asarray(self.currents), np.asarray(self.voltages), scale * np.asarray(self.losses),
                   scale * cycle, np.asarray(self.times), scale * np.asarray(self.energies))
        return [[name, *row] for row in zip(*(column.tolist() for column in columns))]


@dataclass(eq=False)
class TurnWinding:
    """One 'winding' feature: its turns in series (module header), its totals and its records (per depth)."""
    name: str
    mask: np.ndarray                 # host bool (n_elements,): the elements of every turn
    turns: list                      # h_formulation.TransportConductor per turn, in series
    cells: list                      # per turn (block name, i, j, x, y)
    section: float                   # conductor cross-section of a turn [m^2], None: its cell
    factors: np.ndarray              # (turns,) factor of the turn's J_c
    positions: np.ndarray = None     # positions among the window elements (build)
    fill: np.ndarray = None          # (turns,) conductor area / cell area (build: set_fill)
    joined: float = 1.0              # of its first turn, whose current it shows (build)
    voltage: float = 0.0             # sum over the turns [V] of the latest step
    loss: float = 0.0                # [W per depth]
    energy: float = 0.0
    ratio: np.ndarray = None         # (turns,) largest |J| / J_c of the latest step
    highest_ratio: np.ndarray = None   # (turns,) of every accepted step so far
    history: StepRecord = field(default_factory=StepRecord)

    def __post_init__(self):
        self.ratio, self.highest_ratio = np.zeros(len(self.turns)), np.zeros(len(self.turns))

    @property
    def drive(self) -> str:
        return self.turns[0].drive

    @property
    def driven(self) -> bool:
        return self.turns[0].driven

    @property
    def current(self) -> float:
        return self.turns[0].current

    @property
    def circuit_current(self) -> complex:
        return self.turns[0].circuit_current

    @circuit_current.setter
    def circuit_current(self, value) -> None:
        for turn in self.turns:
            turn.circuit_current = value

    def bind(self, label) -> None:
        """Its elements and the order of the turns' elements for turn_ratios (after the turns are bound)."""
        self.positions = np.unique(np.concatenate([turn.positions for turn in self.turns]))
        if len({turn.joined for turn in self.turns}) > 1 and self.drive == 'circuit':
            raise ValueError(f"{label}: winding '{self.name}' is driven by the circuit, but some of its turns are cut "
                             'by a mirror plane and others not: a current through a cut turn divides between the turn '
                             'and its image. Draw it off the plane, or cut every turn')
        self.joined = self.turns[0].joined
        # the elements that are mostly a turn's (all its elements where the mesh is coarse)
        kept = [np.where(turn.share >= 0.5 * turn.share.max())[0] for turn in self.turns]
        self._ratio_rows = np.concatenate([turn.positions[rows] for turn, rows in zip(self.turns, kept)])
        self._ratio_starts = np.cumsum([0] + [rows.size for rows in kept[:-1]])

    def set_fill(self, label, cells) -> None:
        """Conductor share of each turn of the whole cell areas `cells` [m^2]."""
        self.fill = np.ones(cells.shape) if self.section is None else self.section / cells
        if self.fill.max() > 1.0 + 1e-3:
            raise ValueError(f"{label}: the conductors of winding '{self.name}' take {self.fill.max():.3g} times the "
                             f'cell of a turn ({cells.min():.4g} m^2): they do not fit')
        self.fill = np.minimum(self.fill, 1.0)

    def conductor_share(self, n_positions) -> tuple:
        """(fill, fill x J_c factor) per window element, means over the turns it belongs to, 0 outside the winding."""
        share, scaled = np.zeros(n_positions), np.zeros(n_positions)
        for turn, fill, factor in zip(self.turns, self.fill, self.factors):
            share[turn.positions] += fill * turn.share
            scaled[turn.positions] += fill * factor * turn.share
        return share, scaled

    def record(self, time, step_ratio) -> None:
        """An accepted step, after its turns': their sums and the largest J_ratio (per window element) of each."""
        self.voltage = math.fsum(turn.voltage for turn in self.turns)
        self.loss = math.fsum(turn.loss for turn in self.turns)
        self.energy = math.fsum(turn.energy for turn in self.turns)
        self.history.append(time, self.current, self.voltage, self.loss, self.energy)
        self.ratio = np.maximum.reduceat(step_ratio[self._ratio_rows], self._ratio_starts)
        self.highest_ratio = np.maximum(self.highest_ratio, self.ratio)

    def clear(self) -> None:
        self.voltage = self.loss = self.energy = 0.0
        self.ratio, self.highest_ratio = np.zeros(len(self.turns)), np.zeros(len(self.turns))
        self.history = StepRecord()

    def cycle_loss(self, period) -> float:
        return self.history.cycle_loss(period)

    def saved(self) -> tuple:
        return (self.voltage, self.loss, self.energy, self.ratio, self.highest_ratio, self.history.copy())

    def restore(self, state) -> None:
        self.voltage, self.loss, self.energy, self.ratio, self.highest_ratio, history = state
        self.history = history.copy()

    def rows(self, depth) -> list:
        """TURN_COLUMNS per whole turn (both halves of one a mirror plane cuts) at the latest step."""
        return [[number, name, i, j, x, y, turn.joined * turn.current, turn.voltage, depth * turn.joined * turn.loss,
                 depth * turn.joined * turn.energy, float(ratio), float(highest)]
                for number, ((name, i, j, x, y), turn, ratio, highest)
                in enumerate(zip(self.cells, self.turns, self.ratio, self.highest_ratio), start=1)]


def turn_cells(corners, box, turns_x, turns_y) -> list:
    """[(elements, shares)] per cell (i fastest, then j) of a rectangular block box (x0, y0, x1, y1) split into turns_x
    x turns_y equal cells: the share of each triangle (corners (m, 3, 2)) inside the cell. Shares of a triangle sum to 1
    over the block (one that reaches past its edge by round-off belongs to the block alone)."""
    along_x = _strip_shares(corners, (box[0], box[2]), turns_x, 0)
    along_y = _strip_shares(corners, (box[1], box[3]), turns_y, 1)
    owners, columns = np.nonzero(along_x)
    counts = (along_y > 0.0).sum(axis=1)
    first = np.concatenate(([0], np.cumsum(counts)))[:-1]
    rows = np.nonzero(along_y)[1]
    repeats = counts[owners]
    pairs = np.repeat(first[owners], repeats) + np.arange(repeats.sum()) - np.repeat(np.cumsum(repeats) - repeats,
                                                                                     repeats)
    owners, columns, rows = np.repeat(owners, repeats), np.repeat(columns, repeats), rows[pairs]
    shares = along_x[owners, columns] * along_y[owners, rows]   # right where one direction does not cut the triangle
    both = ((along_x > 0.0).sum(axis=1) > 1) & (counts > 1)
    for entry in np.flatnonzero(both[owners]):   # cut along both: clipped
        strip = _clip_strip(corners[owners[entry]], 0, *_edges(box[0], box[2], turns_x, columns[entry]))
        shares[entry] = _area(_clip_strip(strip, 1, *_edges(box[1], box[3], turns_y, rows[entry])))
    shares /= np.bincount(owners, shares, minlength=corners.shape[0])[owners]
    cells = rows * turns_x + columns
    order = np.flatnonzero(shares > 1e-9)
    order = order[np.lexsort((owners[order], cells[order]))]
    bounds = np.searchsorted(cells[order], np.arange(turns_x * turns_y + 1))
    return [(owners[order[start:stop]], shares[order[start:stop]]) for start, stop in zip(bounds[:-1], bounds[1:])]


def _edges(start, end, count, index) -> tuple:
    """Bounds of cell `index` of count equal ones; the outer ones are open (an edge element belongs to them)."""
    step = (end - start) / count
    return (-math.inf if index == 0 else start + index * step,
            math.inf if index == count - 1 else start + (index + 1) * step)


def _strip_shares(corners, bounds, count, axis) -> np.ndarray:
    """(m, count) area share of each triangle in the count equal strips of `bounds` along axis: differences of the
    share below each dividing line (exact for a triangle)."""
    low, middle, high = np.sort(corners[:, :, axis], axis=1).T
    start, end = bounds
    lines = start + (end - start) / count * np.arange(1, count)
    below = np.zeros((corners.shape[0], count + 1))
    below[:, -1] = 1.0
    for number, line in enumerate(lines, start=1):
        with np.errstate(divide='ignore', invalid='ignore'):
            lower = (line - low) ** 2 / ((high - low) * (middle - low))
            upper = 1.0 - (high - line) ** 2 / ((high - low) * (high - middle))
        below[:, number] = np.where(line <= low, 0.0, np.where(line >= high, 1.0, np.where(line <= middle, lower,
                                                                                           upper)))
    shares = np.diff(below, axis=1)
    shares[shares < 1e-9] = 0.0
    return shares / shares.sum(axis=1, keepdims=True)


def _clip_strip(polygon, axis, low, high) -> np.ndarray:
    """The part of a convex polygon (k, 2) with low <= its coordinate along axis <= high."""
    for bound, sign in ((low, 1.0), (high, -1.0)):
        if not math.isfinite(bound) or not len(polygon):
            continue
        inside = sign * (polygon[:, axis] - bound)
        points = []
        for index in range(len(polygon)):
            here, before = inside[index], inside[index - 1]
            if (here >= 0.0) != (before >= 0.0):
                fraction = before / (before - here)
                points.append(polygon[index - 1] + fraction * (polygon[index] - polygon[index - 1]))
            if here >= 0.0:
                points.append(polygon[index])
        polygon = np.array(points).reshape(-1, 2)
    return polygon


def _area(polygon) -> float:
    if len(polygon) < 3:
        return 0.0
    x, y = polygon[:, 0] - polygon[0, 0], polygon[:, 1] - polygon[0, 1]
    return 0.5 * abs(float(x @ np.roll(y, -1) - y @ np.roll(x, -1)))


def check_resolved(label, winding, gram) -> None:
    """ValueError when the turns' constraints (their Gram matrix) are linearly dependent: turns finer than the mesh."""
    scale = 1.0 / np.sqrt(np.diag(gram))
    if float(np.linalg.eigvalsh(gram * scale[:, None] * scale)[0]) < TURN_RANK_LIMIT:
        smallest = min(float(turn.share.sum()) for turn in winding.turns)
        raise ValueError(
            f"{label}: the mesh cannot tell the {len(winding.turns)} turns of winding '{winding.name}' apart (the "
            f'smallest covers {smallest:.2g} elements), so they cannot each carry their own current. Mesh its '
            'domains with elements no longer than one turn is wide or high (a mesh refinement there), or take several '
            'neighbouring turns as one: fewer turns, the current and tapes_parallel times as many')
