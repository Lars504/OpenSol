"""Wall links of the interpolated (Bouzidi, linear) bounce-back of laminar_flow and fluid_flow_3d (host numpy): per
fluid window cell next to a solid cell, the wall position along each lattice link from the drawn geometry (D2Q9:
wall_link_fractions; D3Q19: wall_links_3d, which also lists the wall cells of the momentum-exchange force)."""
import numpy as np

from ...core.cut_cells import crossing_fractions, segment_crossings
from .lattice import DIRECTION_X, DIRECTION_Y, N_DIRECTIONS
from .lattice3d import DIRECTIONS_3D, N_DIRECTIONS_3D

HALFWAY = 0.5   # link fraction of the plain halfway bounce-back (links without a located wall keep it)


def _wrapped_test(solid, periodic_spans):
    """solid(x, y) with the coordinates of each periodic axis (span (lo, hi)) wrapped into [lo, hi)."""
    if all(span is None for span in periodic_spans):
        return solid

    def wrap(value, span):
        # lo + mod(-tiny, period) rounds to hi itself, outside a shape drawn up to the window edge (x < x1): -> lo
        wrapped = span[0] + np.mod(np.asarray(value, dtype=np.float64) - span[0], span[1] - span[0])
        return np.where(wrapped >= span[1], span[0], wrapped)

    def test(*coordinates):
        return solid(*(value if span is None else wrap(value, span)
                       for value, span in zip(coordinates, periodic_spans)))
    return test


def wall_link_fractions(fluid, x_centres, y_centres, solid, periodic_spans=(None, None), dtype=np.float32):
    """(int32 (wx, wy) row per window cell, -1 without a solid link; `dtype` (rows, 8) wall fraction delta of links
    q = 1..8: wall distance from the fluid centre toward its solid neighbour n - c_q over the link length, HALFWAY on
    links without a solid in-window neighbour or without a crossing). solid(x, y) -> bool is the drawn solid region;
    periodic_spans: per axis the window (lo, hi) edges of a periodic axis (links wrap across it, as the kernel), else
    None."""
    wx, wy = fluid.shape
    sizes = (wx, wy)
    links = []
    for q in range(1, N_DIRECTIONS):
        cx, cy = int(DIRECTION_X[q]), int(DIRECTION_Y[q])
        i, j = np.nonzero(fluid)
        source = [i - cx, j - cy]   # pull streaming: population q arrives from n - c_q
        shift = [np.zeros(i.size), np.zeros(i.size)]   # unwrapped neighbour position - wrapped one, per axis [m]
        in_window = np.ones(i.size, dtype=bool)
        for axis, span in enumerate(periodic_spans):
            if span is None:
                in_window &= (source[axis] >= 0) & (source[axis] < sizes[axis])
            else:
                shift[axis] = np.floor_divide(source[axis], sizes[axis]) * (span[1] - span[0])
                source[axis] = np.mod(source[axis], sizes[axis])
        i, j = i[in_window], j[in_window]
        source_i, source_j = source[0][in_window], source[1][in_window]
        shift_x, shift_y = shift[0][in_window], shift[1][in_window]
        walled = ~fluid[source_i, source_j]
        links.append((np.full(int(walled.sum()), q), i[walled], j[walled], source_i[walled], source_j[walled],
                      shift_x[walled], shift_y[walled]))
    direction, i, j, source_i, source_j, shift_x, shift_y = (np.concatenate(values) for values in zip(*links))
    rows = np.full((wx, wy), -1, dtype=np.int32)
    if direction.size == 0:
        return rows, np.zeros((0, N_DIRECTIONS - 1), dtype=dtype)
    cell = i * wy + j
    owners = np.unique(cell)
    rows.ravel()[owners] = np.arange(owners.size, dtype=np.int32)
    solid = _wrapped_test(solid, periodic_spans)
    start_x, start_y = x_centres[i], y_centres[j]
    end_x, end_y = x_centres[source_i] + shift_x, y_centres[source_j] + shift_y
    start_solid = np.asarray(solid(start_x, start_y), dtype=bool)
    straddles = ~start_solid & np.asarray(solid(end_x, end_y), dtype=bool)
    delta = np.full(direction.size, HALFWAY)
    if straddles.any():
        delta[straddles] = crossing_fractions(solid, start_x[straddles], start_y[straddles], end_x[straddles],
                                              end_y[straddles], start_solid[straddles])
    fractions = np.full((owners.size, N_DIRECTIONS - 1), HALFWAY, dtype=dtype)
    fractions[rows.ravel()[cell], direction - 1] = np.clip(delta, 0.0, 1.0)
    return rows, fractions


N_LINKS_3D = N_DIRECTIONS_3D - 1   # fractions per wall row of fluid_flow_3d (directions q = 1..18)


def _solid_source_3d(fluid, link, periodic):
    """bool window: the source n - link of the cell lies in the window (periodic axes wrap) and is solid."""
    shifted = np.roll(~fluid, tuple(int(value) for value in link), axis=(0, 1, 2))   # shifted[r] = solid[r - link]
    for axis in range(3):
        if link[axis] and not periodic[axis]:
            index = [slice(None)] * 3
            index[axis] = slice(0, int(link[axis])) if link[axis] > 0 else slice(int(link[axis]), None)
            shifted[tuple(index)] = False
    return shifted


def mirrored_wall_links_3d(fluid, faces, periodic=(False, False, False)):
    """(int64 flat window cells, int64 link index q, int64 (3, n) link) of the D3Q19 links that cross one of the outer
    `faces` alone (slip faces on model mirror planes) from a fluid cell of the host bool window mask onto the mirror
    image of a solid window cell. The step bounces them back halfway (lattice3d face_link): their momentum goes into the
    image solid, and by symmetry the image fluid gives the drawn solid the same along the plane."""
    fluid = np.asarray(fluid, dtype=bool)
    cells, directions = [], []
    for face in faces:
        axis = 'xyz'.index(face[0])
        lo = face.endswith('lo')
        at_plane = 0 if lo else fluid.shape[axis] - 1
        layer = fluid.take([at_plane], axis=axis)
        for q in range(1, N_DIRECTIONS_3D):
            link = DIRECTIONS_3D[q]
            if link[axis] != (1 if lo else -1):   # the source n - c_q lies beyond the face
                continue
            along = np.where(np.arange(3) == axis, 0, link)
            position = list(np.nonzero(layer & _solid_source_3d(layer, along, periodic)))
            position[axis] = position[axis] + at_plane
            cells.append(np.ravel_multi_index(position, fluid.shape))
            directions.append(np.full(cells[-1].size, q, dtype=np.int64))
    if not cells:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros((3, 0), dtype=np.int64)
    directions = np.concatenate(directions)
    return np.concatenate(cells), directions, np.asarray(DIRECTIONS_3D, dtype=np.int64)[directions].T


def wall_links_3d(fluid, centres=None, solid=None, periodic_spans=(None, None, None), dtype=np.float32):
    """D3Q19 wall links of a host bool window fluid mask: (int32 window rows, -1 without a solid link; int32 (n_rows,)
    flat window index (C order, the kernels' n) of each row, ascending; `dtype` (n_rows, N_LINKS_3D) wall fraction delta
    of links q = 1..18, the wall distance from the fluid centre toward its solid source n - c_q over the link length,
    HALFWAY on links without a solid in-window source or without a located crossing). centres: per axis float64 window
    cell centres; solid(x, y, z) -> bool the drawn solid region (None: every fraction HALFWAY, the rows alone serve the
    momentum-exchange force of halfway walls); periodic_spans: per axis the window (lo, hi) edges of a periodic axis
    (links wrap across it, as the kernels), else None. Links leaving the window across a non-periodic face are face
    links (outer faces), never rows."""
    fluid = np.asarray(fluid, dtype=bool)
    shape = fluid.shape
    periodic = tuple(span is not None for span in periodic_spans)
    links = [DIRECTIONS_3D[q] for q in range(1, N_DIRECTIONS_3D)]
    walled = np.zeros(shape, dtype=bool)
    for link in links:
        walled |= _solid_source_3d(fluid, link, periodic)
    walled &= fluid
    cells = np.flatnonzero(walled).astype(np.int32)
    del walled
    rows = np.full(shape, -1, dtype=np.int32)
    rows.ravel()[cells] = np.arange(cells.size, dtype=np.int32)
    fractions = np.full((cells.size, N_LINKS_3D), HALFWAY, dtype=dtype)
    if solid is None or cells.size == 0:
        return rows, cells, fractions
    solid = _wrapped_test(solid, periodic_spans)
    index = np.unravel_index(cells.astype(np.int64), shape)
    starts = tuple(np.asarray(axis_centres, dtype=np.float64)[axis_index]
                   for axis_centres, axis_index in zip(centres, index))
    start_solid = np.asarray(solid(*starts), dtype=bool)
    for q, link in enumerate(links, start=1):
        selected = np.flatnonzero(_solid_source_3d(fluid, link, periodic).ravel()[cells])
        if selected.size == 0:
            continue
        ends = []
        for axis in range(3):
            source = index[axis][selected] - int(link[axis])
            axis_centres = np.asarray(centres[axis], dtype=np.float64)
            span = periodic_spans[axis]
            if span is None:
                ends.append(axis_centres[source])   # in the window: a row link never crosses a non-periodic face
            else:
                size = shape[axis]
                ends.append(axis_centres[np.mod(source, size)]
                            + np.floor_divide(source, size) * (span[1] - span[0]))
        link_starts = tuple(start[selected] for start in starts)
        link_start_solid = start_solid[selected]
        straddles = ~link_start_solid & np.asarray(solid(*ends), dtype=bool)
        delta = np.full(selected.size, HALFWAY)
        if straddles.any():
            delta[straddles] = segment_crossings(solid, tuple(start[straddles] for start in link_starts),
                                                 tuple(end[straddles] for end in ends), link_start_solid[straddles])
        fractions[selected, q - 1] = np.clip(delta, 0.0, 1.0)
    return rows, cells, fractions
