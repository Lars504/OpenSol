"""Fields on the cells of a polar / spherical window: MappedGrid (the cells and how a picture over the drawing plane is
painted from them) and MappedFieldData (a stored field that keeps its cells and paints its picture when it is read)."""
import hashlib
import itertools
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from ..viz.display_reduce import pixel_reduction, point_bins, reduce_points_into
from .field_data import FieldData, one_value
from .geometry import DomainMap

KEPT_PICTURE_BYTES = 256 << 20   # painted pictures and the cell of each pixel, kept for the next read
_FIELD_TOKENS = itertools.count()


class _RecentlyUsed:
    """The results of the last reads up to max_bytes (at least the newest one), whichever thread asks."""

    def __init__(self, max_bytes):
        self._max_bytes, self._held_bytes, self._held = max_bytes, 0, OrderedDict()
        self._lock = threading.Lock()

    def get(self, key, make):
        """The value kept under key, else make() -> (value, its bytes)."""
        with self._lock:
            if key in self._held:
                self._held.move_to_end(key)
                return self._held[key][0]
        value, n_bytes = make()
        with self._lock:
            if key not in self._held:
                self._held[key] = (value, n_bytes)
                self._held_bytes += n_bytes
            while self._held_bytes > self._max_bytes and len(self._held) > 1:
                self._held_bytes -= self._held.popitem(last=False)[1][1]
        return value


_KEPT = _RecentlyUsed(KEPT_PICTURE_BYTES)


@dataclass(frozen=True, eq=False)
class MappedGrid:
    """The window cells of a polar / spherical domain (a cylindrical sector: of its (r, phi) plane): edges, centres
    (logical: r - radius_min, angle - angle_min), the radial widths and the factors of r_c d_angle (along r, along the
    angle), all 1D float64."""
    domain_map: DomainMap
    x_edges: np.ndarray
    y_edges: np.ndarray
    x_centres: np.ndarray
    y_centres: np.ndarray
    radial: np.ndarray
    arc_along_r: np.ndarray
    arc_along_angle: np.ndarray
    _facts: dict = field(default_factory=dict, repr=False)   # small answers: pixels -> (shape, reduction), ...

    ARRAYS = ('x_edges', 'y_edges', 'x_centres', 'y_centres', 'radial', 'arc_along_r', 'arc_along_angle')

    @cached_property
    def digest(self) -> str:
        parts = [repr(self.domain_map).encode()]
        parts += [np.ascontiguousarray(getattr(self, name), dtype=np.float64).tobytes() for name in self.ARRAYS]
        return hashlib.sha256(b'|'.join(parts)).hexdigest()[:16]

    @property
    def shape(self) -> tuple:
        return self.x_edges.size - 1, self.y_edges.size - 1

    def mapped_centres(self) -> tuple:
        """float64 (nx, ny) drawing-plane (x, y) of the cell centres [m]."""
        return self.domain_map.to_physical(self.x_centres[:, None], self.y_centres[None, :])

    def picture_shape(self, max_pixels) -> tuple:
        """((n_u, n_v) square pixels over the sector's box, DisplayReduction | None: pixels coarser than the finest cell
        skip cells)."""
        key = ('shape', max_pixels)
        if key not in self._facts:
            if max_pixels < 1:
                raise ValueError(f'max_pixels must be >= 1, got {max_pixels}')
            x_min, x_max, y_min, y_max = self.domain_map.extent()
            width, height = x_max - x_min, y_max - y_min
            finest = float(min(self.radial.min(), self.arc_along_r.min() * self.arc_along_angle.min()))
            pixel = max(finest, math.sqrt(width * height / max_pixels))
            n_u, n_v = max(1, int(width / pixel)), max(1, int(height / pixel))
            if n_u * n_v > max_pixels:   # float rounding guard
                n_u = max(1, max_pixels // n_v)
            self._facts[key] = (n_u, n_v), pixel_reduction('nearest', (pixel / finest, pixel / finest), exact=False)
        return self._facts[key]

    def picture(self, cells, max_pixels) -> np.ndarray:
        """float32 picture of cell values (shape): every pixel the cell that holds its centre, NaN outside the
        sector."""
        shape = self.picture_shape(max_pixels)[0]
        flat, inside = _KEPT.get(('pixels', self.digest, shape), lambda: self._pixel_cells(shape))
        return np.where(inside, np.ravel(cells)[flat], np.float32(np.nan)).reshape(shape)

    def _pixel_cells(self, shape):
        """((flat cell index, inside the sector) per pixel, bytes)."""
        (n_u, n_v), (x_min, x_max, y_min, y_max) = shape, self.domain_map.extent()
        width, height = x_max - x_min, y_max - y_min
        x_logical, y_logical = self.domain_map.to_logical(
            (x_min + (np.arange(n_u) + 0.5) * (width / n_u))[:, None],
            (y_min + (np.arange(n_v) + 0.5) * (height / n_v))[None, :])
        x_edges, y_edges = self.x_edges, self.y_edges
        inside = ((x_logical >= x_edges[0]) & (x_logical <= x_edges[-1])
                  & (y_logical >= y_edges[0]) & (y_logical <= y_edges[-1]))
        cells_x, cells_y = (np.clip(np.searchsorted(edges, coordinate, side='right') - 1, 0, edges.size - 2)
                            for edges, coordinate in ((x_edges, x_logical), (y_edges, y_logical)))
        flat = np.where(inside, cells_x * (y_edges.size - 1) + cells_y, 0).astype(np.int64).ravel()
        inside = inside.ravel()
        return (flat, inside), flat.nbytes + inside.nbytes

    def most_per_pixel(self, shape) -> int:
        """Cell centres in the fullest pixel of a picture of this shape."""
        key = ('most', shape)
        if key not in self._facts:
            self._facts[key] = self._bins(shape)[0].most
        return self._facts[key]

    def reduced(self, picture, cells, mode, signed) -> np.ndarray:
        """picture with the cells whose centres lie in each pixel reduced into it (display_reduce.reduce_points_into: a
        one-cell peak survives; 'mean' weighted by the cells' drawing-plane areas)."""
        bins, areas, pixel_area = self._bins(picture.shape)
        return reduce_points_into(picture, np.ravel(cells), bins, mode, signed, areas, pixel_area)

    def _bins(self, shape):
        """(display_reduce.PointBins of the cell centres in the pixels, cell areas dr r_c d_angle [m^2] (flat), pixel
        area [m^2])."""
        def make():
            points = np.stack([np.ravel(centres) for centres in self.mapped_centres()], axis=1)
            areas = (self.radial[:, None] * np.outer(self.arc_along_r, self.arc_along_angle)).ravel()
            x_min, x_max, y_min, y_max = self.domain_map.extent()
            bins = point_bins(points, (x_min, x_max, y_min, y_max), shape)
            found = bins, areas, (x_max - x_min) * (y_max - y_min) / (shape[0] * shape[1])
            return found, areas.nbytes + bins.order.nbytes + bins.starts.nbytes + bins.pixels.nbytes
        return _KEPT.get(('bins', self.digest, shape), make)

    def native_field(self, physics, component, cells, info, time, time_label, plane, mesh) -> FieldData:
        """FieldData of the cells themselves: axes ('r', 'phi' | 'theta'), centres r [m] and angle [rad], extent of the
        cell edges, mapped_centres the drawing-plane centres. cells: a fresh array."""
        window_map, x_edges, y_edges = self.domain_map, self.x_edges, self.y_edges
        x_centres, y_centres = (0.5 * (edges[:-1] + edges[1:]) for edges in (x_edges, y_edges))
        extent = (window_map.radius_min + float(x_edges[0]), window_map.radius_min + float(x_edges[-1]),
                  window_map.angle_min + float(y_edges[0]), window_map.angle_min + float(y_edges[-1]))
        return FieldData(physics, component, cells, extent, info, time, time_label,
                         x_centers=window_map.radius_min + x_centres, y_centers=window_map.angle_min + y_centres,
                         axes=('r', 'theta' if window_map.axisymmetric else 'phi'), plane=plane,
                         mapped_centres=tuple(np.array(centres, dtype=np.float64) for centres in self.mapped_centres()),
                         mesh=mesh)


class MappedFieldData(FieldData):
    """A stored FieldData of a polar / spherical window: it keeps the cells (one number where all are equal) and paints
    values and the display image from them when they are read, so a run keeps cells, not pictures. The pictures are
    read-only and shared; painted() gives arrays of one's own, native_cells() the cells. dataclasses.replace of one
    gives a painted FieldData: use its methods to keep the cells."""
    keeps_cells = True

    def __new__(cls, *args, **fields):
        return FieldData(*args, **fields) if args or fields else object.__new__(cls)   # dataclasses.replace

    def __init__(self):
        pass   # filled by mapped_field

    @property
    def cells(self) -> np.ndarray:
        """float32 (nr, n_angle) values of the window cells (read-only)."""
        return np.broadcast_to(self._cells, self.grid.shape)

    @property
    def values(self):
        def make():
            if self._mode is None:
                values = self.grid.picture(self.cells, self.max_pixels)
            else:
                base = _KEPT.get((self._token, None), lambda: self._own(self.grid.picture(self.cells, self.max_pixels)))
                values = self.grid.reduced(base, self.cells, self._mode, self.info.signed)
            return self._own(values)
        return _KEPT.get((self._token, self._mode), make)

    @staticmethod
    def _own(values):
        values.setflags(write=False)
        return values, values.nbytes

    @property
    def display(self):
        if self.display_mode is None:
            return None
        reduction = pixel_reduction(self.display_mode, (self.grid.most_per_pixel(self.grid.picture_shape(
            self.max_pixels)[0]),), exact=False)
        if reduction is None:   # no pixel holds several cells: shown as it is
            return None
        return self._changed(_mode=self.display_mode, display_mode=None, reduction=reduction,
                             time_label=self._display_label)

    @property
    def stored_bytes(self) -> int:
        return int(self._cells.nbytes)

    def _changed(self, **attributes):
        other = object.__new__(type(self))
        other.__dict__.update(self.__dict__)
        other.__dict__.update(attributes)
        return other

    def without_display(self):
        return self._changed(display_mode=None)

    def relabelled(self, time_label):
        return self._changed(time_label=time_label)

    def blank(self):
        return self._changed(_cells=np.full((1, 1), np.nan, dtype=np.float32), _token=next(_FIELD_TOKENS))

    def painted(self) -> FieldData:
        """FieldData with an own copy of the picture (the display image stays shared)."""
        return FieldData(self.physics, self.component, np.array(self.values), self.extent, self.info, self.time,
                         self.time_label, native_shape=self.native_shape, plane=self.plane, mesh=self.mesh,
                         reduction=self.reduction, display=self.display)

    def native_cells(self) -> FieldData:
        return self.grid.native_field(self.physics, self.component, np.array(self.cells), self.info, self.time,
                                      self.time_label, self.plane, self.mesh)


def mapped_field(grid, physics, component, cells, max_pixels, display_mode, info, time, time_label, plane,
                 mesh) -> MappedFieldData:
    """MappedFieldData of float32 cell values (kept, not copied): a picture of at most max_pixels pixels, and with a
    display_mode (display_reduce.REDUCTION_MODES) its display image where a pixel holds several cell centres."""
    if np.size(cells) != 1 and np.shape(cells) != grid.shape:
        raise ValueError(f"{physics}.{component}: {np.shape(cells)} values for {grid.shape} cells")
    result = object.__new__(MappedFieldData)
    result.__dict__.update(
        grid=grid, max_pixels=int(max_pixels), display_mode=display_mode, _mode=None, _token=next(_FIELD_TOKENS),
        _cells=one_value(np.asarray(cells, dtype=np.float32)), _display_label=time_label, physics=physics,
        component=component, extent=grid.domain_map.extent(), info=info, time=time, time_label=time_label,
        x_centers=None, y_centers=None, native_shape=tuple(int(count) for count in grid.shape), plane=plane,
        axes=('x', 'y'), unfolded=False, mapped_centres=None, mesh=mesh, triangulation=None,
        active_triangles=None, elements=None,
        reduction=grid.picture_shape(int(max_pixels))[1])
    return result
