"""The points along a line that reads the solution of an element mesh, for triangles and tetrahedra alike: how many
(sample_line), in which of the elements that hold a point (upper_side), and the host bytes of a line curve. Host
numpy."""
import math

import numpy as np

from .outline_fields import WALL_TOLERANCE, holding_elements

LINE_SAMPLES = 4000             # sample_line: largest number along one line (as profiles of tensor grids)
LINES_KEPT = 64                 # lines kept per domain
UPPER_DIRECTION = (1.0, 0.5698, 0.3247)   # upper_side: along no facet of a regular mesh
_KEPT_ARRAYS = {2: 5, 3: 7}     # per point of a kept line, by dimension: coordinates, element, reference, ...
_PROFILE_ARRAYS = {2: 4, 3: 5}  # ... of one stored profile: distance, value, coordinates


def line_curve_bytes(lines, dimensions) -> int:
    """Host bytes of `lines` line curves at LINE_SAMPLES points: the kept points of sample_line with their elements and
    one stored profile (float64)."""
    return lines * LINE_SAMPLES * 8 * (_KEPT_ARRAYS[dimensions] + _PROFILE_ARRAYS[dimensions])


def _corners(mesh) -> np.ndarray:
    return mesh.tets if hasattr(mesh, 'tets') else mesh.triangles


def sample_line(mesh, locate, start, end, spacing) -> tuple:
    """(distance from start [m] (n,), points (n, d) [m], elements (n,) (-1 outside), reference (n, d)), read-only,
    uniform along the line start -> end: `spacing` [m] apart, closer where the elements of the window it meets are
    smaller (at least two points over the smallest extent of one along the line), at most LINE_SAMPLES. locate(points)
    -> (elements, reference); a point that several elements hold: upper_side."""
    start, end = np.array(start, dtype=np.float64), np.array(end, dtype=np.float64)
    length, samples = math.dist(start, end), 0
    along = (end - start) / length
    while True:
        wanted = min(LINE_SAMPLES, max(2, math.ceil(length / spacing - 1e-9) + 1))
        if wanted <= samples:
            break
        samples = wanted
        distance = np.linspace(0.0, length, samples)
        points = start + (distance / length)[:, None] * (end - start)
        elements, reference = locate(points)
        met = np.unique(elements[in_window(mesh, points) & (elements >= 0)])
        if samples == LINE_SAMPLES or not met.size:
            break
        extents = np.ptp(mesh.points[_corners(mesh)[met]] @ along, axis=1)
        spacing = min(spacing, float(extents.min()) / 2.0)
    line = (distance, points, *upper_side(mesh, points, elements, reference))
    for array in line:
        array.flags.writeable = False
    return line


def in_window(mesh, points) -> np.ndarray:
    """Bool per point (n, d): inside the closed window of the mesh (slack 1e-9 of its longest side)."""
    low, high = np.reshape(np.asarray(mesh.window, dtype=np.float64), (2, -1))
    slack = 1e-9 * float((high - low).max())
    return ((points >= low - slack) & (points <= high + slack)).all(axis=1)


def upper_side(mesh, points, elements, reference) -> tuple:
    """(elements, reference) of located points (`points` (p, d)) with one rule where several elements hold a point (a
    facet, an edge or a node; WALL_TOLERANCE): the element a small step along UPPER_DIRECTION enters, so the upper side
    in x, then y, then z, as a sample on a cell edge of a tensor grid reads the upper cell (on the upper faces of the
    window: the step turned inwards). Where no element lies there (the surface of a body) the one the step leaves
    least; equal ones: the lowest number. The element found first would change with the rounding of the points. A point
    held by a curved tetrahedron stays where it was found."""
    smallest = np.full(len(elements), np.inf)
    inside = np.flatnonzero(elements >= 0)
    smallest[inside] = np.minimum(reference[inside].min(axis=1), 1.0 - reference[inside].sum(axis=1))
    rows = np.flatnonzero(smallest <= WALL_TOLERANCE)
    if not rows.size:
        return elements, reference
    row, element, moved = holding_elements(mesh, elements[rows], reference[rows])
    low, high = np.reshape(np.asarray(mesh.window, dtype=np.float64), (2, -1))
    at_top = points[rows] >= high - WALL_TOLERANCE * (high - low)
    steps = np.where(at_top, -1.0, 1.0) * UPPER_DIRECTION[:len(low)]
    slopes = _reference_slopes(mesh, element, moved)   # d(reference) / d(x) (m, d, d)
    slopes = np.concatenate([-slopes.sum(axis=1, keepdims=True), slopes], axis=1)   # of the d + 1 barycentric ones
    rates = np.einsum('mfc,mc->mf', slopes, steps[row]) / np.linalg.norm(slopes, axis=2)   # across each facet
    on_facet = np.column_stack([1.0 - moved.sum(axis=1), moved]) <= WALL_TOLERANCE
    left = np.where(on_facet, np.maximum(-rates, 0.0), 0.0).sum(axis=1)   # 0: the step stays inside
    order = np.lexsort((element, np.round(left, 9), row))
    row, first = np.unique(row[order], return_index=True)
    chosen = order[first]
    if hasattr(mesh, 'tets') and mesh.curved:
        curved = np.zeros(len(rows), dtype=bool)
        curved[row] = np.add.reduceat(mesh.curved_elements()[element[order]], first, dtype=np.int64) > 0
        row, chosen = row[~curved[row]], chosen[~curved[row]]
    elements, reference = np.array(elements), np.array(reference)
    elements[rows[row]], reference[rows[row]] = element[chosen], moved[chosen]
    return elements, reference


def _reference_slopes(mesh, elements, reference) -> np.ndarray:
    """d(reference) / d(x) (m, d, d) of elements at their reference points: triangles by their curved (P2) map, which a
    straight one does not have."""
    if hasattr(mesh, 'tets'):
        from .elements3d import tetrahedron_geometry
        return tetrahedron_geometry(mesh, elements).inverse
    from .elements import element_geometry
    return element_geometry(mesh, elements, reference[:, None, :], 2).inverse[:, 0]
