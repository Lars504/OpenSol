"""Cells of a 2D grid that the outline of a drawn object may cross, found from the outlines alone, and the material at
the fine samples of such cells: all samples of any other cell share one material, so one of them is enough
(subpixel_geometry). Cartesian and polar (r, phi) grids; outlines and cell lists on the host, samples on the run
backend."""
import math

import numpy as np

from .geometry import (GEOMETRY_KINDS, POLYGON_KINDS, _mapped_section_mask, bounding_box, composite_inputs, outline,
                       paint_material_index)

_CURVE_DEVIATION = 0.05       # x the smallest radial (x) cell width: chords of a curved outline lie this close to it
_ROUNDING = 1e-9              # x the window's coordinates: outlines closer to a sample than this may cross its cell
_FAR_ROUNDING = 1e-12         # the same x the coordinates of the chord
_CHORDS_AT_ONCE = 1 << 16     # chords (and pieces of chords) looked up at once: bounds the memory of long outlines
_CELLS_AT_ONCE = 1 << 20      # cells of chord boxes listed at once
_PIECES = 16                  # pieces that one step cuts a long chord into at most
_TURN = 2.0 * math.pi


class SampledCells:
    """The box that the samples of each window cell span (x_axis, y_axis: (first, last) sample position per grid cell)
    and which cells a chord may cross. Padding cells repeat the nearest window centre, which lies inside the box of the
    outermost window cell: they are crossed with it. polar: core.metric.Coordinates or a geometry.DomainMap, of which
    only radius_min and angle_min are read (x = r - radius_min, y the angle)."""

    def __init__(self, x_axis, y_axis, window, polar):
        self.shape = (x_axis[0].size, y_axis[0].size)
        self.window, self.polar = window, polar
        self.x_low, self.x_high = (side[window[0]] for side in x_axis)
        self.y_low, self.y_high = (side[window[1]] for side in y_axis)
        deviation = _CURVE_DEVIATION * float(np.min(self.x_high - self.x_low))
        if polar is not None:
            self.x_low, self.x_high = self.x_low + polar.radius_min, self.x_high + polar.radius_min
            self.y_low, self.y_high = self.y_low + polar.angle_min, self.y_high + polar.angle_min
            self.margin = _ROUNDING * float(self.x_high[-1])
        else:
            deviation = min(deviation, _CURVE_DEVIATION * float(np.min(self.y_high - self.y_low)))
            self.margin = _ROUNDING * float(max(np.abs(side).max() for side in (self.x_low, self.x_high, self.y_low,
                                                                                self.y_high)))
        self.deviation = deviation

    def crossed(self, names, shapes, z=None) -> dict:
        """{name: sorted int64 flat cells} that the outline of each object may cross (primitives and arrays, 3D: their
        cross-section at height z): every cell with samples on both sides of it, and a few more beside it."""
        n_cells = self.shape[0] * self.shape[1]
        found, waiting, count = [], [], 0
        for owner, name in enumerate(names):
            for chords, deviation in _outline_chords(name, shapes, z, self.deviation):
                waiting.append((chords, np.full(len(chords), deviation), np.full(len(chords), owner)))
                count += len(chords)
                if count >= _CHORDS_AT_ONCE:
                    self._look_up(waiting, found)
                    waiting, count = [], 0
        if waiting:
            self._look_up(waiting, found)
        keys = np.unique(np.concatenate(found)) if found else np.zeros(0, dtype=np.int64)
        bounds = np.searchsorted(keys, np.arange(len(names) + 1, dtype=np.int64) * n_cells)
        return {name: keys[bounds[owner]:bounds[owner + 1]] - owner * n_cells for owner, name in enumerate(names)}

    def _look_up(self, parts, found):
        """Append to found the unique keys (owner x cells + flat cell) of the chords' cells; a chord whose box spans
        more than two cells along both axes is cut first."""
        pending = [tuple(np.concatenate(arrays) for arrays in zip(*parts))]
        n_x, n_y = self.shape
        while pending:
            chords, deviation, owner = pending.pop()
            boxes, slack = self._boxes(chords, deviation)
            x_first, x_stop = _cell_range(self.x_low, self.x_high, *boxes[0])
            ranges = [_cell_range(self.y_low, self.y_high, *angles) for angles in boxes[1:]]
            across = x_stop - x_first
            along = sum(np.maximum(stop - first, 0) for first, stop in ranges)
            length = np.hypot(chords[:, 2] - chords[:, 0], chords[:, 3] - chords[:, 1])
            met = (across > 0) & (along > 0)
            long = met & (np.minimum(across, along) > 2) & (length > slack)
            whole = met & ~long
            for first, stop in ranges:
                rows = np.flatnonzero(whole & (stop > first))
                i_range = _with_padding(x_first[rows], x_stop[rows], self.x_low.size, self.window[0], n_x)
                j_range = _with_padding(first[rows], stop[rows], self.y_low.size, self.window[1], n_y)
                cells = np.cumsum((i_range[1] - i_range[0]) * (j_range[1] - j_range[0]))
                for block in np.split(np.arange(rows.size), np.flatnonzero(np.diff(cells // _CELLS_AT_ONCE)) + 1):
                    found.append(np.unique(_box_cells([side[block] for side in i_range],
                                                      [side[block] for side in j_range], n_y,
                                                      owner[rows[block]] * (n_x * n_y))))
            rows = np.flatnonzero(long)
            pieces = np.minimum(2 * np.maximum(across[rows], along[rows]), _PIECES)
            for start in range(0, rows.size, _CHORDS_AT_ONCE // _PIECES):
                block = slice(start, start + _CHORDS_AT_ONCE // _PIECES)
                pending.append(_cut(chords[rows[block]], deviation[rows[block]], owner[rows[block]], pieces[block]))

    def _boxes(self, chords, deviation) -> tuple:
        """([(x low, x high), (y low, y high), ...] of the chords widened by their slack [m], that slack); polar:
        (r, phi) boxes, the angles once per turn that can reach the window."""
        x_a, y_a, x_b, y_b = chords.T
        slack = deviation + self.margin + _FAR_ROUNDING * np.abs(chords).max(axis=1)
        if self.polar is None:
            return [(np.minimum(x_a, x_b) - slack, np.maximum(x_a, x_b) + slack),
                    (np.minimum(y_a, y_b) - slack, np.maximum(y_a, y_b) + slack)], slack
        step_x, step_y = x_b - x_a, y_b - y_a
        square = step_x ** 2 + step_y ** 2
        foot = np.clip(-(x_a * step_x + y_a * step_y) / np.where(square > 0.0, square, 1.0), 0.0, 1.0)
        nearest = np.hypot(x_a + foot * step_x, y_a + foot * step_y)
        radii = nearest - slack, np.maximum(np.hypot(x_a, y_a), np.hypot(x_b, y_b)) + slack
        angle = np.arctan2(y_a, x_a)
        # the short way round: the origin is not on the chord
        turned = np.mod(np.arctan2(y_b, x_b) - angle + math.pi, _TURN) - math.pi
        around = nearest <= 2.0 * slack
        widening = 2.0 * slack / np.where(around, 1.0, nearest) + _ROUNDING
        low = np.where(around, self.polar.angle_min, angle + np.minimum(turned, 0.0) - widening)
        span = np.where(around, _TURN, np.abs(turned) + 2.0 * widening)
        low = self.polar.angle_min + np.mod(low - self.polar.angle_min, _TURN)
        return [radii, (low, low + span), (low - _TURN, low + span - _TURN)], slack


def _cell_range(low, high, start, stop) -> tuple:
    """(first, stop) window cells whose sample box [low, high] meets [start, stop] (none: stop <= first)."""
    return np.searchsorted(high, start, side='left'), np.searchsorted(low, stop, side='right')


def _with_padding(first, stop, count, window, n_cells) -> tuple:
    """(first, stop) grid cells of window cell ranges, the padding included where they hold the outermost cell."""
    return (np.where(first == 0, 0, first + window.start),
            np.where(stop == count, n_cells, stop + window.start))


def _box_cells(x_range, y_range, n_y, offsets) -> np.ndarray:
    """offset + flat index of every cell of the boxes x_range x y_range."""
    n_across, n_along = x_range[1] - x_range[0], y_range[1] - y_range[0]
    counts = n_across * n_along
    box = np.repeat(np.arange(counts.size), counts)
    place = np.arange(box.size) - np.repeat(np.cumsum(counts) - counts, counts)
    i, j = np.divmod(place, n_along[box])
    return offsets[box] + (x_range[0][box] + i) * n_y + y_range[0][box] + j


def _cut(chords, deviation, owner, pieces) -> tuple:
    """The chords cut into `pieces` equal ones each."""
    chord = np.repeat(np.arange(pieces.size), pieces)
    piece = np.arange(chord.size) - np.repeat(np.cumsum(pieces) - pieces, pieces)
    start, step = chords[chord, :2], chords[chord, 2:] - chords[chord, :2]
    ends = [start + step * (count / pieces[chord])[:, None] for count in (piece, piece + 1)]
    return np.concatenate(ends, axis=1), deviation[chord], owner[chord]


def _outline_chords(name, shapes, z, deviation):
    """Yield ((n, 4) chord ends x, y, x, y [m], their largest distance from the outline [m]) of a primitive or array."""
    shape = shapes[name]
    values = shape.values
    if shape.kind == 'array':
        columns = values['nx'] * values['ny']
        offsets = np.stack(np.meshgrid(np.arange(values['nx']) * values['pitch_x'],
                                       np.arange(values['ny']) * values['pitch_y'], indexing='ij'), axis=-1)
        offsets = np.tile(offsets.reshape(-1, 2), 2)
        for first in values['inputs'][::columns]:   # of every layer along z
            for leaf in outline_objects([first], shapes):
                for chords, error in _outline_chords(leaf, shapes, z, deviation):
                    copies = max(1, _CHORDS_AT_ONCE // max(len(chords), 1))
                    for start in range(0, len(offsets), copies):
                        yield (chords[None, :, :] + offsets[start:start + copies, None, :]).reshape(-1, 4), error
        return
    curved = shape.kind not in ('rectangle', 'box', 'cad_solid', *POLYGON_KINDS)
    segments, error = 4, 0.0
    if curved:   # r (1 - cos(half the angle of a chord)) <= r angle^2 / 8, r at most half the diagonal of the box
        x0, y0, x1, y1 = bounding_box(name, shapes)
        radius = 0.5 * math.hypot(x1 - x0, y1 - y0)
        segments = max(8, math.ceil(_TURN * math.sqrt(radius / (8.0 * deviation))))
        error = radius * (_TURN / segments) ** 2 / 8.0
    for polyline in outline(name, shapes, segments, z):
        yield np.concatenate((polyline[:-1], polyline[1:]), axis=1), error


def outline_objects(names, shapes) -> list:
    """The objects whose outlines bound those of `names`, each once: their primitives and arrays."""
    found = {}

    def visit(name):
        kind = GEOMETRY_KINDS[shapes[name].kind]
        if kind.composite and kind.name != 'array':
            for item in composite_inputs(kind, shapes[name].values):
                visit(item)
        else:
            found[name] = None
    for name in names:
        visit(name)
    return list(found)


class CellPainter:
    """Materials at the samples of the cells that outlines may cross: `crossed` = SampledCells.crossed of the
    outline_objects of the materials' expanded selections (3D: at height z). An object is tested at all samples of the
    cells that its own outline may cross, at one sample per cell elsewhere."""

    def __init__(self, expanded_selections, shapes, crossed, xp, z=None):
        self.expanded, self.shapes, self.crossed, self.xp, self.z = expanded_selections, shapes, crossed, xp, z
        self.boxes = {}
        for name in crossed:
            x0, y0, x1, y1 = bounding_box(name, shapes)
            margin = 1e-6 * (abs(x0) + abs(x1) + abs(y0) + abs(y1))   # rounded tests accept points beyond the box
            self.boxes[name] = (x0 - margin, y0 - margin, x1 + margin, y1 + margin)

    def paint(self, cells, x, y, one):
        """int16 (cells, x samples, y samples) paint_material_index at the drawing-plane positions x, y (that shape, on
        xp) of the sorted flat `cells`, which hold every crossed cell between their first and last one; one = the host
        (x, y) of any one sample per cell."""
        extent = [(float(axis.min()), float(axis.max())) for axis in one]

        def object_mask(name):
            shape = self.shapes.get(name)
            if shape is None or GEOMETRY_KINDS[shape.kind].entity_kind != 'domain':
                return None
            part = self._part(name, cells, x, y, one, extent)
            return None if part is None else ((slice(part[0], part[0] + len(part[1])),), part[1])
        return paint_material_index(self.expanded, object_mask, x.shape, self.xp)

    def _part(self, name, *batch):
        """(first cell, fresh bool mask of the samples of the cells from there on) of an object, None where it holds
        none of the batch."""
        kind, values = GEOMETRY_KINDS[self.shapes[name].kind], self.shapes[name].values
        if not kind.composite or kind.name == 'array':
            return self._outlined(name, *batch)
        if kind.name == 'difference':
            base = self._part(values['base'], *batch)
            for other in values['subtract'] if base is not None else ():
                part = self._part(other, *batch)
                if part is not None:
                    _combine(base, part, lambda kept, removed: kept & ~removed)
            return base
        if kind.name == 'intersection':
            parts = []
            for item in values['inputs']:
                parts.append(self._part(item, *batch))
                if parts[-1] is None:
                    return None
            first, stop = max(part[0] for part in parts), min(part[0] + len(part[1]) for part in parts)
            shared = first, self.xp.ones((max(stop - first, 0),) + batch[1].shape[1:], dtype=bool)
            for part in parts:
                _combine(shared, part, lambda held, other: held & other)
            return shared
        parts = [part for part in (self._part(item, *batch) for item in values['inputs']) if part is not None]
        if len(parts) < 2:
            return parts[0] if parts else None
        first, stop = min(part[0] for part in parts), max(part[0] + len(part[1]) for part in parts)
        union = first, self.xp.zeros((stop - first,) + batch[1].shape[1:], dtype=bool)
        for part in parts:
            _combine(union, part, lambda held, added: held | added)
        return union

    def _outlined(self, name, cells, x, y, one, extent):
        """_part of a primitive or an array."""
        x0, y0, x1, y1 = self.boxes[name]
        (x_low, x_high), (y_low, y_high) = extent
        own = self.crossed[name]
        own = own[np.searchsorted(own, cells[0]):np.searchsorted(own, cells[-1], side='right')]
        if not own.size and (x0 > x_high or x1 < x_low or y0 > y_high or y1 < y_low):
            return None
        own = np.searchsorted(cells, own)
        single = (one[0] >= x0) & (one[0] <= x1) & (one[1] >= y0) & (one[1] <= y1)
        single[own] = False
        single = np.flatnonzero(single)
        if not single.size and not own.size:
            return None
        first = int(min(rows[0] for rows in (single, own) if rows.size))
        stop = int(max(rows[-1] for rows in (single, own) if rows.size)) + 1
        xp, shapes, z = self.xp, self.shapes, self.z
        if own.size == stop - first:
            return first, _mapped_section_mask(name, shapes, x[first:stop], y[first:stop], xp, z)
        mask = xp.zeros((stop - first,) + x.shape[1:], dtype=bool)
        if single.size:
            inside = _mapped_section_mask(name, shapes, *(xp.asarray(axis[single]) for axis in one), xp, z)
            mask[xp.asarray(single - first)] = inside[:, None, None]
        if own.size:
            rows = xp.asarray(own)
            mask[rows - first] = _mapped_section_mask(name, shapes, x[rows], y[rows], xp, z)
        return first, mask


def _combine(target, other, operation):
    """target = operation(target, other) in place on the cells that both (first cell, mask) hold."""
    (first, mask), (start, values) = target, other
    low, high = max(first, start), min(first + len(mask), start + len(values))
    if high > low:
        mask[low - first:high - first] = operation(mask[low - first:high - first], values[low - start:high - start])
