"""Surface mode shapes of the structural types beam, frame, plate and shell (result kind 'mode_shapes'): the display
body of their members / mid-surface (tubes, slabs of the plate thickness) and the displacement of every resonance of the
last eigenfrequency solve on it. Host numpy."""
# A structural solver has no solid surface, so its mode_surface() builds one here for the mode player (viz.mode_player):
# - members (beam, frame): each element a closed tube of four faces through `samples` cross-sections along its axis. The
#   sections turn rigidly with the member: u = u_axis + theta x r, both from line_fem.member_curves (Hermite cubics,
#   linear along the axis), so bending, torsion and axial modes all show. Cross-section = the equal-area square (frame)
#   or the rectangle of the same A and I (beam), its half widths clipped to DISPLAY_HALF_WIDTHS x structure size: a true
#   member is often a fraction of a pixel wide. The clip changes the drawing only.
# - plate / shell: closed slabs between the underside and the upper side of the section (+- h / 2, or the heights of a
#   layered one) along the normal n: u(z) = u(z_n) + theta x (z - z_n) n, z_n the height whose motion the solver gives:
#   0, or the neutral height of a layered plate, which does not move in the plane. Density = mass per area / height, so
#   the kinetic energy density of the page (rho |u|^2) is the mean over the layers. Ribs of a shell are bars of true
#   size.
# Triangles are counter-clockwise seen from outside, as in mode_shapes.py. No stress is kept: displacement only.
from dataclasses import dataclass
from typing import Callable

import numpy as np

from ...fem.line_fem import member_curves
from .mode_shapes import MODE_SHAPES_KIND, PHASE_CONVENTION

DISPLAY_HALF_WIDTHS = (0.002, 0.05)   # smallest / largest drawn half width of a member / extent of the structure
SECTION_SAMPLES = 5                   # cross-sections per element
MAX_TUBE_NODES = 400_000              # above this many surface nodes fewer cross-sections per element (at least 2)
_CORNERS = np.array([[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]])   # (e2, e3), counter-clockwise about +e1


@dataclass(frozen=True, eq=False)
class ModeSurface:
    """Display body of a structural solver: node positions, triangles, density and the map of a solution vector to the
    node displacements."""
    nodes: np.ndarray                                   # float64 (n, 3) [m]
    triangles: np.ndarray                               # int32 (m, 3), counter-clockwise seen from outside
    density: np.ndarray                                 # float64 (n,) [kg/m^3]
    window: tuple                                       # (low corner (3,), high corner (3,)) [m]
    displacement: Callable[[np.ndarray], np.ndarray]    # solution vector (n_dofs,) -> (n, 3) [m]
    as_drawn: bool = True                               # False: pieces placed in space, x and y are not the drawing's


def display_half_widths(half_widths, size) -> np.ndarray:
    """Half widths [m] clipped to DISPLAY_HALF_WIDTHS x size (largest extent of the structure [m])."""
    return np.clip(half_widths, DISPLAY_HALF_WIDTHS[0] * size, DISPLAY_HALF_WIDTHS[1] * size)


def tube_surface(starts, ends, axes, half_widths, density, truss, window, local_ends) -> ModeSurface:
    """ModeSurface of straight elements starts -> ends (m, 3) with local axes (m, 3, 3) (rows e1, e2, e3) and drawn half
    widths (m, 2) along e2, e3; density (m,) kg/m^3; truss (m,) bool; local_ends(vector) -> (m, 2, 6) end displacements
    and rotations in the local axes."""
    m = len(starts)
    samples = min(SECTION_SAMPLES, max(2, MAX_TUBE_NODES // (4 * m)))
    length = np.linalg.norm(ends - starts, axis=1)
    offsets = _CORNERS[None] * half_widths[:, None, :]                              # (m, 4, 2) along e2, e3
    ring = np.einsum('mcd,mdi->mci', offsets, axes[:, 1:])                          # (m, 4, 3) global
    xi = np.linspace(0.0, 1.0, samples)
    axis_points = starts[:, None] + xi[None, :, None] * (ends - starts)[:, None]    # (m, samples, 3)
    nodes = (axis_points[:, :, None] + ring[:, None]).reshape(-1, 3)
    section, corner = (index.ravel() for index in np.meshgrid(np.arange(samples - 1), np.arange(4), indexing='ij'))
    a, b = 4 * section + corner, 4 * section + (corner + 1) % 4
    last = 4 * (samples - 1)
    one = np.concatenate([np.stack([a, b, b + 4], axis=1), np.stack([a, b + 4, a + 4], axis=1),   # the four sides
                          [[0, 2, 1], [0, 3, 2], [last, last + 1, last + 2], [last, last + 2, last + 3]]])   # end caps
    triangles = (one[None] + (4 * samples * np.arange(m))[:, None, None]).reshape(-1, 3)

    def displacement(vector):
        values = local_ends(vector)
        moves, turns = member_curves(values[:, :, :3], values[:, :, 3:], length, samples, truss)   # (m, samples, 3)
        across = offsets[:, None]                                                   # (m, 1, 4, 2)
        y, z = across[..., 0], across[..., 1]
        turn_x, turn_y, turn_z = (turns[:, :, None, k] for k in range(3))
        local = moves[:, :, None] + np.stack([turn_y * z - turn_z * y, -turn_x * z, turn_x * y], axis=-1)
        return np.einsum('mai,msca->msci', axes, local).reshape(-1, 3)

    return ModeSurface(nodes=nodes, triangles=triangles.astype(np.int32), density=np.repeat(density, 4 * samples),
                       window=window, displacement=displacement)


def slab_surface(points, normals, triangles, below, above, density, window, mid_motion, piece=0,
                 neutral=0.0) -> ModeSurface:
    """ModeSurface of slabs on surface triangles (m, 3) (indices into points (n_points, 3), counter-clockwise about the
    unit normals at their corners (m, 3, 3)), from `below` under the surface to `above` it along the normal [m] (float
    or (m,)): one closed body per connected set of triangles of one piece number, `below` and `above`, so that steps of
    a layered section and the lines where pieces meet keep their true shape. density (m,) kg/m^3 per triangle;
    mid_motion(vector) -> (displacement of the points at height `neutral` (m,), rotation), each (n_points, 3) global."""
    m, n_points = len(triangles), len(points)
    piece, below, above, neutral = (np.broadcast_to(np.asarray(values, dtype=np.float64), (m,))
                                    for values in (piece, below, above, neutral))
    body = np.unique(np.stack([piece, below, above], axis=1), axis=0, return_inverse=True)[1].reshape(-1)
    used, first, inverse = np.unique((body[:, None] * n_points + triangles).ravel(), return_index=True,
                                     return_inverse=True)
    faces = np.asarray(inverse).reshape(-1, 3)
    n, points_used, owner = used.size, used % n_points, first // 3
    share = np.bincount(faces.ravel(), minlength=n)

    def nodal(values):
        return np.bincount(faces.ravel(), weights=np.repeat(values, 3), minlength=n) / share

    normal, middle = normals.reshape(-1, 3)[first], nodal(neutral)
    nodes = np.concatenate([points[points_used] + above[owner][:, None] * normal,
                            points[points_used] - below[owner][:, None] * normal])          # top, then bottom
    edges = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    rim = edges[~np.isin(edges[:, 0] * n + edges[:, 1], edges[:, 1] * n + edges[:, 0])]   # no neighbour across it
    a, b = rim[:, 0], rim[:, 1]
    triangles_drawn = np.concatenate([faces, faces[:, ::-1] + n, np.stack([a + n, b + n, b], axis=1),
                                      np.stack([a + n, b, a], axis=1)])
    up, down = (above[owner] - middle)[:, None] * normal, (below[owner] + middle)[:, None] * normal

    def displacement(vector):
        moves, turns = (values[points_used] for values in mid_motion(vector))
        return np.concatenate([moves + np.cross(turns, up), moves - np.cross(turns, down)])

    return ModeSurface(nodes=nodes, triangles=triangles_drawn.astype(np.int32), density=np.tile(nodal(density), 2),
                       window=window, displacement=displacement)


def rib_surface(rib, window) -> ModeSurface:
    """ModeSurface of a bound shell_ribs.ShellRib: per element a bar of its area between its outer fibres."""
    section, count = rib.section, len(rib.pairs)
    height = section.above + section.below
    shift = 0.5 * (section.above - section.below)                  # middle of the drawn bar over the centroid
    points = rib.positions + (section.eccentricity + shift) * rib.axes[:, None, 2]

    def local_ends(vector):
        ends = rib.local_ends(vector).reshape(count, 2, 6)         # of the centroid
        ends[:, :, 0] += shift * ends[:, :, 4]
        ends[:, :, 1] -= shift * ends[:, :, 3]
        return ends
    return tube_surface(points[:, 0], points[:, 1], rib.axes,
                        np.broadcast_to([0.5 * section.constants.area / height, 0.5 * height], (count, 2)), rib.rho,
                        np.zeros(count, dtype=bool), window, local_ends)


def joined_surface(surfaces, as_drawn=True) -> ModeSurface:
    """One ModeSurface of several bodies on one solution vector, in the window of the first."""
    starts = np.cumsum([0, *(len(surface.nodes) for surface in surfaces)])
    return ModeSurface(
        nodes=np.concatenate([surface.nodes for surface in surfaces]),
        triangles=np.concatenate([surface.triangles + start for surface, start in zip(surfaces, starts)]).astype(
            np.int32),
        density=np.concatenate([surface.density for surface in surfaces]), window=surfaces[0].window,
        as_drawn=as_drawn,
        displacement=lambda vector: np.concatenate([surface.displacement(vector) for surface in surfaces]))


def structural_mode_shapes_result(solver, name) -> dict:
    """'mode_shapes' result (schema.RESULT_KIND_DOCS) of the last eigenfrequency solve of a structural solver on its
    mode_surface(); ValueError before such a solve."""
    solve = solver.eigen_solve
    if solve is None:
        raise ValueError(f"mode_shapes '{name}': not solved yet (run an eigenfrequency study)")
    surface = solver.mode_surface()
    resonances = list(solve.resonances)
    real = np.zeros((len(resonances), len(surface.nodes), 3), dtype=np.float32)
    for index, resonance in enumerate(resonances):
        real[index] = surface.displacement(resonance.displacement)
    low, high = (np.asarray(corner, dtype=np.float64) for corner in surface.window)
    window = np.concatenate([low, high])
    if not surface.as_drawn:
        window[[0, 1, 3, 4]] = np.nan          # no mirror images across the faces of the drawing
    return {'kind': MODE_SHAPES_KIND, 'nodes': surface.nodes, 'triangles': surface.triangles,
            'resonance_number': np.arange(1, len(resonances) + 1, dtype=np.int32),
            'frequency': np.array([resonance.frequency for resonance in resonances], dtype=np.float64),
            'q_factor': np.full(len(resonances), np.nan), 'displacement_re': real,
            'displacement_im': np.zeros_like(real), 'bloch_k': np.zeros(3), 'periodic': np.zeros(3, dtype=np.int8),
            'period': high - low, 'window': window, 'phase_convention': PHASE_CONVENTION,
            'unit': 'm', 'density': surface.density}
