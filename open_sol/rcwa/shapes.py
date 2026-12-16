"""Shapes of patterned RCWA layers (Bar for 1D gratings; Rectangle, Circle, Polygon for 2D ones) and their area
fractions per raster cell, the sub-cell area averaging of the permittivity raster.

The unit cell spans [-Px/2, Px/2) x [-Py/2, Py/2); cell (i, j) is centred at -P/2 + (i + 1/2) P / N. Shapes repeat
with the lattice (a shape crossing the cell edge wraps around); their half extent may be at most one period. Bars and
unrotated rectangles get exact overlap fractions; circles, polygons and rotated rectangles the fraction of
`supersample` x `supersample` sub-points per cell inside the shape (circles closed, polygons even-odd)."""
import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Bar:
    """1D grating bar of `width` [m] centred at x = `center` [m], made of `material` (a medium spec)."""
    center: float
    width: float
    material: object


@dataclass(frozen=True)
class Rectangle:
    """2D rectangle of `size` (w, h) [m] centred at `center` (x, y) [m], rotated by `angle_deg` (counter-clockwise)."""
    center: tuple
    size: tuple
    material: object
    angle_deg: float = 0.0


@dataclass(frozen=True)
class Circle:
    """2D disk of `radius` [m] centred at `center` (x, y) [m]."""
    center: tuple
    radius: float
    material: object


@dataclass(frozen=True)
class Polygon:
    """2D simple polygon of `vertices` ((x, y), ...) [m] (either orientation; even-odd rule)."""
    vertices: tuple
    material: object


def cell_edges(period, cells):
    """Cell edges [m] of one axis: -P/2 + i P / N, i = 0..N."""
    return -0.5 * period + np.arange(cells + 1) * (period / cells)


def _wrap(value, period):
    """value shifted by whole periods into [-P/2, P/2)."""
    return value - period * math.floor(value / period + 0.5)


def interval_fraction(low, high, period, cells):
    """Covered fraction of each cell of [low, high] repeated with `period` (exact overlap lengths)."""
    if not high >= low:
        raise ValueError(f'interval [{low:g}, {high:g}] has a negative length')
    if high - low > period * (1.0 + 1e-12):
        raise ValueError(f'interval of length {high - low:g} m is longer than the period {period:g} m')
    shift = _wrap(low, period) - low
    low, high = low + shift, high + shift
    edges = cell_edges(period, cells)
    covered = np.zeros(cells)
    for image in (-period, 0.0, period):
        covered += np.clip(np.minimum(edges[1:], high + image) - np.maximum(edges[:-1], low + image), 0.0, None)
    return np.minimum(covered / (period / cells), 1.0)


def bar_fraction(bar, period, cells):
    """Cell fractions (cells,) of a Bar in a 1D period."""
    center, width = float(bar.center), float(bar.width)
    if not (math.isfinite(center) and math.isfinite(width) and width >= 0.0):
        raise ValueError(f'bar needs a finite center and a width >= 0, got {bar!r}')
    return interval_fraction(center - 0.5 * width, center + 0.5 * width, period, cells)


def shape_fraction(shape, periods, cells, supersample):
    """Cell fractions (nx, ny) of a 2D shape in the (Px, Py) unit cell."""
    px, py = periods
    nx, ny = cells
    if isinstance(shape, Rectangle) and float(shape.angle_deg) % 90.0 == 0.0:
        width, height = (float(value) for value in shape.size)
        if (float(shape.angle_deg) / 90.0) % 2.0 == 1.0:
            width, height = height, width
        cx, cy = (float(value) for value in shape.center)
        return np.outer(interval_fraction(cx - 0.5 * width, cx + 0.5 * width, px, nx),
                        interval_fraction(cy - 0.5 * height, cy + 0.5 * height, py, ny))
    inside, (cx, cy), (half_x, half_y) = _inside_test(shape)
    if half_x > px * (1.0 + 1e-12) or half_y > py * (1.0 + 1e-12):
        raise ValueError(f'{type(shape).__name__} extends more than one period from its centre: {shape!r}')
    supersample = int(supersample)
    if supersample < 1:
        raise ValueError(f'supersample must be >= 1, got {supersample}')
    # sub-point coordinates relative to the shape centre wrapped into the unit cell; images of the lattice +-1
    xs = cell_edges(px, nx * supersample)[:-1] + 0.5 * px / (nx * supersample) - _wrap(cx, px)
    ys = cell_edges(py, ny * supersample)[:-1] + 0.5 * py / (ny * supersample) - _wrap(cy, py)
    mask = np.zeros((xs.size, ys.size), dtype=bool)
    for image_x in (-px, 0.0, px):
        x = (xs - image_x)[:, None]
        if np.min(np.abs(x)) > half_x:
            continue
        for image_y in (-py, 0.0, py):
            y = (ys - image_y)[None, :]
            if np.min(np.abs(y)) > half_y:
                continue
            mask |= inside(x, y)
    return mask.reshape(nx, supersample, ny, supersample).mean(axis=(1, 3))


def _inside_test(shape):
    """(inside(x, y) -> bool array for coordinates relative to the centre, centre (x, y), half extents (x, y))."""
    if isinstance(shape, Circle):
        radius = float(shape.radius)
        if not (math.isfinite(radius) and radius >= 0.0):
            raise ValueError(f'circle radius must be finite and >= 0, got {shape.radius!r}')
        return (lambda x, y: x * x + y * y <= radius * radius), _point(shape.center), (radius, radius)
    if isinstance(shape, Rectangle):
        width, height = (float(value) for value in shape.size)
        if not (width >= 0.0 and height >= 0.0):
            raise ValueError(f'rectangle size must be >= 0, got {shape.size!r}')
        angle = math.radians(float(shape.angle_deg))
        cos, sin = math.cos(angle), math.sin(angle)

        def inside_rectangle(x, y):
            return (np.abs(x * cos + y * sin) <= 0.5 * width) & (np.abs(-x * sin + y * cos) <= 0.5 * height)
        half_x = 0.5 * (abs(width * cos) + abs(height * sin))
        half_y = 0.5 * (abs(width * sin) + abs(height * cos))
        return inside_rectangle, _point(shape.center), (half_x, half_y)
    if isinstance(shape, Polygon):
        vertices = np.asarray(shape.vertices, dtype=np.float64)
        if vertices.ndim != 2 or vertices.shape[1] != 2 or vertices.shape[0] < 3 or not np.all(np.isfinite(vertices)):
            raise ValueError(f'polygon needs >= 3 finite (x, y) vertices, got {shape.vertices!r}')
        low, high = vertices.min(axis=0), vertices.max(axis=0)
        center = 0.5 * (low + high)
        relative = vertices - center
        edges = [(relative[i - 1], relative[i]) for i in range(len(relative))
                 if relative[i - 1][1] != relative[i][1]]   # horizontal edges never cross a horizontal ray

        def inside_polygon(x, y):
            x, y = np.broadcast_arrays(x, y)
            inside = np.zeros(x.shape, dtype=bool)
            for (x0, y0), (x1, y1) in edges:
                crosses = (y0 > y) != (y1 > y)
                inside ^= crosses & (x < x0 + (x1 - x0) * (y - y0) / (y1 - y0))
            return inside
        return inside_polygon, (float(center[0]), float(center[1])), tuple(0.5 * (high - low))
    raise TypeError(f'2D shapes are Rectangle, Circle or Polygon, got {type(shape).__name__}')


def _point(value):
    x, y = (float(component) for component in value)
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f'shape centre must be finite, got {value!r}')
    return x, y
