"""Film spaces on curves: the cells of a 1D model (line_film_space) and the outline of an axisymmetric solid in the
(r, z) plane at azimuthal order m (outline_film_space), with the film parts as ordered chains for profiles. Host numpy,
scipy inside functions."""
# Reference coordinate t in [0, 1]: a cell from its left to its right node, a mesh edge from its lower to its higher
# node (fem.elements.edge_geometry). Local dofs (first node, second node, middle).
#
# Outline. The solid lies on the LEFT of the arc direction s (counter-clockwise around it: in the (r, z) half plane from
# the bottom of the axis over the outer wall to the top), so the outward normal is n = (t_z, -t_r) whatever the node
# numbering of an edge. dA = 2 pi r ds, r = x - axis_x. grad_s u = (du/ds, -j (m / r) u) (space header).
# Axis (r = 0, where the film of a disk's top or bottom face ends): m = 0 needs no condition (the weight r makes du/ds
# r = 0 natural); a field of order m >= 1 must vanish there, else m^2 u^2 / r is not integrable, so its axis dofs are
# held at 0. For the P2 functions that vanish at r = 0 the integrand m^2 N_i N_j / r is a polynomial on a flat edge, which
# the Gauss points (never at r = 0) integrate exactly.
# Corners keep one shared dof: thickness and potential are continuous and the flux of one side enters the other. The
# helium that gathers in inner ones: corners.py; the force of the surface at convex ones: convex_edges.py.
# Curvature of the wall (> 0: concave towards the helium): along the arc kappa_s = n . x'' / |x'|^2 of the quadratic
# edge (n out of the solid; relative error (angle of the edge)^2 / 16; 0 on straight edges), around the axis kappa_phi =
# -n_r / r (wall of a hole of radius R: n_r = -1, 1 / R; outside of a sphere: -1 / R).
# A polygon (every spline is one) keeps kappa_s = 0: its turns may be real corners, and turn / length of a mesh edge
# would grow without limit there as the mesh is refined, until a sound drawing "fills". drawn_bends tells what an arc
# misses.
from dataclasses import dataclass

import numpy as np

from .space import FilmSpace, checked_order, compressed_dofs, filled_facets, volume_links

STRAIGHT_GAUSS_DEGREE = 7     # 4 points: P2 mass x r exact, margin for (m / r)^2 away from the axis
CURVED_GAUSS_DEGREE = 9       # 5 points on quadratic edges
AXIS_TOLERANCE = 1e-9         # x the largest radius: a node this close to the axis lies on it


@dataclass(frozen=True, eq=False)
class FilmChain:
    """One connected film part of a curve, in the direction of rising arc length."""
    elements: np.ndarray      # int64 (k,) film elements in order
    dofs: np.ndarray          # int64 (p,) dofs in order, middle dofs included; a closed chain repeats its first dof last
    arc_length: np.ndarray    # (p,) [m] from the chain's start at those dofs
    closed: bool


def curve_basis(order, t) -> np.ndarray:
    """(..., 2 | 3) values of the curve basis (first node, second node, middle) at t (...)."""
    t = np.asarray(t, dtype=np.float64)
    if order == 1:
        return np.stack([1.0 - t, t], axis=-1)
    return np.stack([(1.0 - t) * (1.0 - 2.0 * t), t * (2.0 * t - 1.0), 4.0 * t * (1.0 - t)], axis=-1)


def curve_basis_slopes(order, t) -> np.ndarray:
    """(..., 2 | 3) d/dt of curve_basis."""
    t = np.asarray(t, dtype=np.float64)
    if order == 1:
        return np.stack([np.full_like(t, -1.0), np.ones_like(t)], axis=-1)
    return np.stack([4.0 * t - 3.0, 4.0 * t - 1.0, 4.0 - 8.0 * t], axis=-1)


_STRAIGHT = 1e-3                      # [deg] a smaller turn between two mesh edges is round-off of one straight side
_ARC_TURNS = 3                        # turns the same way that make an arc of straight sides (a chamfer has 2)


class CurveFilmSpace(FilmSpace):
    """Film on a curve. chains: its parts as FilmChain; edge_lengths (m,) [m]; forward (m,) bool: arc length rises
    from the first to the second local node of the element; otherwise the FilmSpace interface."""

    def __init__(self, *, edge_lengths, forward, **data):
        super().__init__(**data)
        self.edge_lengths = edge_lengths
        self.forward = forward
        self.chains = _chains(self.element_dofs, edge_lengths, forward, self.n_dofs)

    def _basis_at(self, reference) -> np.ndarray:
        return curve_basis(self.order, reference)


class LineFilmSpace(CurveFilmSpace):
    """Film on cells of a 1D model (flat, uniform across); gradient component x; areas and energies hold for the
    `depth` [m] across; points (m, q, 1), normals +y."""
    kind = 'line'
    gradient_names = ('x',)


class OutlineFilmSpace(CurveFilmSpace):
    """Film on mesh edges around an axisymmetric solid (module header); gradient components (s, phi); points (m, q, 2)
    = drawing plane (x, y = z), normals (m, q, 2); radius (m, q) [m] from the axis; mesh: the TriangleMesh."""
    kind = 'outline'
    gradient_names = ('s', 'phi')

    def __init__(self, *, mesh, radius, **data):
        super().__init__(**data)
        self.mesh = mesh
        self.radius = radius


def drawn_bends(space, largest_turn) -> np.ndarray:
    """(m,) kappa_s [1/m] (> 0: hollow) that an OutlineFilmSpace misses on arcs drawn as straight sides, 0 elsewhere:
    sides between two of at least _ARC_TURNS turns in a row the same way, each below largest_turn [deg], have the mean
    of both turns / their length, whatever the mesh on them (an arc in steps of theta: 1 + theta^2 / 24 times its
    curvature)."""
    mesh, result = space.mesh, np.zeros(space.n_elements)
    ends = mesh.points[mesh.edges[space.element_entities]]
    along = (ends[:, 1] - ends[:, 0]) * np.where(space.forward, 1.0, -1.0)[:, None]
    plain = (mesh.edge_curve[space.element_entities] < 0) & ~space.free_surface
    for chain in space.chains:
        elements = np.tile(chain.elements, 2 if chain.closed else 1)                 # twice around: no arc is cut
        a, b = along[elements[:-1]], along[elements[1:]]
        turns = -np.degrees(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1)))
        inside = plain[elements[:-1]] & plain[elements[1:]]
        corner = np.flatnonzero((np.abs(turns) > _STRAIGHT) | ~inside)               # behind this element
        turns = np.where(inside & (np.abs(turns) < largest_turn), turns, 0.0)[corner]
        run = np.cumsum(np.diff(np.sign(turns), prepend=0.0) != 0.0)
        long_enough = (np.bincount(run, minlength=1)[run] >= _ARC_TURNS) & (turns != 0.0)
        starts = np.concatenate([[0.0], np.cumsum(space.edge_lengths[elements])])[corner + 1]
        for k in np.flatnonzero(long_enough[:-1] & (run[1:] == run[:-1])):
            result[elements[corner[k] + 1:corner[k + 1] + 1]] = (
                np.radians(0.5 * (turns[k] + turns[k + 1])) / (starts[k + 1] - starts[k]))
    return result


def end_tangents(space, bent=True) -> tuple:
    """(tail, head, leaving, arriving), (m, 2) each: ends of the elements of an OutlineFilmSpace along the arc and the
    tangents there (length [m] of the element); bent: of the quadratic edges, else of their chords."""
    mesh, forward = space.mesh, space.forward[:, None]
    nodes = mesh.points[mesh.edges[space.element_entities]]
    middle = mesh.midside_points[space.element_entities] if bent else nodes.mean(axis=1)
    tail, head = np.where(forward, nodes[:, 0], nodes[:, 1]), np.where(forward, nodes[:, 1], nodes[:, 0])
    return tail, head, 4.0 * middle - 3.0 * tail - head, tail + 3.0 * head - 4.0 * middle


def chain_pairs(space) -> tuple:
    """(first (k,), second (k,)): every two neighbouring film elements of a curve, along the arc."""
    first = [chain.elements if chain.closed else chain.elements[:-1] for chain in space.chains]
    second = [np.roll(chain.elements, -1) if chain.closed else chain.elements[1:] for chain in space.chains]
    return np.concatenate(first), np.concatenate(second)


def signed_turn(before, after) -> np.ndarray:
    """[deg] from tangents (k, 2) of an outline to the next ones, > 0: convex solid (it lies on the left)."""
    return np.degrees(np.arctan2(before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0], (before * after).sum(axis=1)))


def _chains(element_dofs, lengths, forward, n_dofs) -> tuple:
    """FilmChain per connected part; ValueError where more than two film ends meet."""
    import scipy.sparse
    from scipy.sparse.csgraph import breadth_first_order, connected_components
    count = len(element_dofs)
    tail = np.where(forward, element_dofs[:, 0], element_dofs[:, 1])
    head = np.where(forward, element_dofs[:, 1], element_dofs[:, 0])
    if max(np.bincount(tail).max(), np.bincount(head).max()) > 1:
        raise ValueError('superfluid film: more than two ends of the film meet at one point of the outline (two coated '
                         'solids touch at a corner): separate or merge the solids, or coat only one of them')
    starting = np.full(n_dofs, -1, dtype=np.int64)
    starting[tail] = np.arange(count)
    following = starting[head]                                                       # -1: the chain ends here
    linked = np.flatnonzero(following >= 0)
    graph = scipy.sparse.csr_matrix((np.ones(len(linked)), (linked, following[linked])), shape=(count, count))
    n_chains, labels = connected_components(graph, directed=False)
    has_previous = np.zeros(count, dtype=bool)
    has_previous[following[linked]] = True
    starts = np.full(n_chains, -1, dtype=np.int64)
    openings = np.flatnonzero(~has_previous)
    starts[labels[openings]] = openings
    closed = starts < 0
    first_of = np.unique(labels, return_index=True)[1]
    starts[closed] = first_of[closed]
    chains = []
    for start, loop in zip(starts, closed):
        elements = breadth_first_order(graph, int(start), directed=True, return_predecessors=False).astype(np.int64)
        ends = np.concatenate([[0.0], np.cumsum(lengths[elements])])
        nodes = np.concatenate([tail[elements], head[elements[-1:]]])
        if element_dofs.shape[1] == 3:
            dofs = np.empty(2 * len(elements) + 1, dtype=np.int64)
            arc = np.empty(len(dofs))
            dofs[::2], dofs[1::2] = nodes, element_dofs[elements, 2]
            arc[::2], arc[1::2] = ends, 0.5 * (ends[1:] + ends[:-1])
        else:
            dofs, arc = nodes, ends
        chains.append(FilmChain(elements, dofs, arc, bool(loop)))
    return tuple(chains)


def line_film_space(edges, cells=None, order=2, depth=1.0) -> LineFilmSpace:
    """LineFilmSpace on the cell edges (n + 1,) [m] of a 1D model; cells: the coated ones (None: all, int indices or a
    bool mask, several parts allowed); depth [m] across the line (1: everything per metre)."""
    from ...fem.quadrature import gauss_line
    order = checked_order(order)
    edges = np.asarray(edges, dtype=np.float64).reshape(-1)
    if edges.size < 2 or not np.isfinite(edges).all() or not (np.diff(edges) > 0.0).all():
        raise ValueError('superfluid film: the line needs at least two finite, strictly ascending cell edges')
    if not (np.isfinite(depth) and depth > 0.0):
        raise ValueError(f'superfluid film: the depth across the line must be > 0, got {depth!r}')
    n_cells = edges.size - 1
    chosen = np.arange(n_cells, dtype=np.int64) if cells is None else np.asarray(cells)
    if chosen.dtype == bool:
        if chosen.shape != (n_cells,):
            raise ValueError(f'superfluid film: the cell mask {chosen.shape} does not match the {n_cells} cells')
        chosen = np.flatnonzero(chosen)
    chosen = np.unique(chosen.astype(np.int64))
    if not chosen.size:
        raise ValueError('superfluid film: no cell of the line carries the film')
    if chosen[0] < 0 or chosen[-1] >= n_cells:
        raise ValueError(f'superfluid film: cell indices must lie in 0 to {n_cells - 1}')
    local_ids = np.stack([chosen, chosen + 1] + ([n_cells + 1 + chosen] if order == 2 else []), axis=1)
    element_dofs, entities = compressed_dofs(local_ids)
    middles = 0.5 * (edges[1:] + edges[:-1])
    dof_points = np.concatenate([edges, middles])[entities][:, None]
    t, rule_weights = gauss_line(STRAIGHT_GAUSS_DEGREE)
    lengths = (edges[1:] - edges[:-1])[chosen]
    shape = (len(chosen), len(t))
    return LineFilmSpace(
        order=order, element_dofs=element_dofs, dof_entities=entities, dof_points=dof_points,
        basis=curve_basis(order, t), derivatives=curve_basis_slopes(order, t)[..., None],
        weights=float(depth) * lengths[:, None] * rule_weights,
        dual_vectors=np.broadcast_to((1.0 / lengths)[:, None, None, None], shape + (1, 1)),
        points=(edges[chosen][:, None] + lengths[:, None] * t)[..., None],
        normals=np.broadcast_to(np.array([0.0, 1.0]), shape + (2,)), reference_points=t, element_entities=chosen,
        parent_elements=chosen, edge_lengths=lengths, forward=np.ones(len(chosen), dtype=bool))


def outline_film_space(mesh, film_edges, solid_elements, *, azimuthal_order=0, axis_x=0.0, order=2,
                       filled_elements=None) -> OutlineFilmSpace:
    """OutlineFilmSpace on film_edges (int mesh edges, e.g. space.exposed_facets(mesh.edge_elements, ...)) of a
    TriangleMesh in the (r, z) plane, r = x - axis_x; solid_elements: bool per element, the coated solid (exactly one
    side of every edge); azimuthal_order m >= 0 of exp(-j m phi). filled_elements: bool per element, volumes full of
    helium; film_edges then hold their free surfaces too (exposed facets of solid | filled), which become free_surface
    elements, and the parts a volume touches are joined."""
    from ...fem.elements import edge_geometry
    from ...fem.quadrature import gauss_line
    order = checked_order(order)
    if int(azimuthal_order) != azimuthal_order or azimuthal_order < 0:
        raise ValueError(f'superfluid film: the azimuthal order must be an integer >= 0, got {azimuthal_order!r}')
    film_edges = np.unique(np.asarray(film_edges, dtype=np.int64))
    if not film_edges.size:
        raise ValueError('superfluid film: no mesh edge carries the film (choose objects with a free surface)')
    solid, outer, free_surface = filled_facets(mesh.edge_elements, film_edges, solid_elements, filled_elements)
    local_edge = np.argmax(mesh.element_edges[solid] == film_edges[:, None], axis=1)
    forward = mesh.edge_signs[solid, local_edge] > 0     # lower -> higher node is ccw for the solid: it lies on the left

    nodes = mesh.edges[film_edges].astype(np.int64)
    local_ids = np.concatenate([nodes, mesh.n_points + film_edges[:, None]], axis=1) if order == 2 else nodes
    element_dofs, entities = compressed_dofs(local_ids)
    geometry_order = order                               # as fem.dofs: straight edges for linear, curved for quadratic
    curved = geometry_order == 2 and bool((mesh.edge_curve[film_edges] >= 0).any())
    t, rule_weights = gauss_line(CURVED_GAUSS_DEGREE if curved else STRAIGHT_GAUSS_DEGREE)
    points, slopes, tangents = edge_geometry(mesh, film_edges, t, geometry_order)
    direction = np.where(forward, 1.0, -1.0)[:, None]
    tangents = tangents * direction[..., None]
    normals = np.stack([tangents[..., 1], -tangents[..., 0]], axis=-1)

    is_node = entities < mesh.n_points
    dof_points = np.empty((len(entities), 2))
    dof_points[is_node] = mesh.points[entities[is_node]]
    dof_points[~is_node] = mesh.midside_points[entities[~is_node] - mesh.n_points]
    radius = points[..., 0] - float(axis_x)
    dof_radius = dof_points[:, 0] - float(axis_x)
    tolerance = AXIS_TOLERANCE * float(np.abs(dof_radius).max())
    if dof_radius.min() < -tolerance or not (radius > 0.0).all():
        raise ValueError(f'superfluid film: the outline reaches the axis side r < 0 (axis at x = {axis_x:.6g} m); draw '
                         'the body on the side r >= 0 only')
    held = dof_radius <= tolerance if azimuthal_order else None
    curvatures = np.zeros(points.shape[:2] + (2,))
    curvatures[..., 1] = -normals[..., 0] / radius
    bent = np.flatnonzero(mesh.edge_curve[film_edges] >= 0)
    if bent.size:                                        # x'' of the quadratic edge, whatever the order of the space
        ends = mesh.points[nodes[bent]]
        second = 4.0 * (ends[:, 0] + ends[:, 1] - 2.0 * mesh.midside_points[film_edges[bent]])
        curvatures[bent, :, 0] = np.einsum('mqc,mc->mq', normals[bent], second) / slopes[bent] ** 2
    dual = np.zeros(points.shape[:2] + (1, 2))
    dual[..., 0, 0] = direction / slopes
    return OutlineFilmSpace(
        mesh=mesh, radius=radius, order=order, element_dofs=element_dofs, dof_entities=entities, dof_points=dof_points,
        basis=curve_basis(order, t), derivatives=curve_basis_slopes(order, t)[..., None],
        weights=2.0 * np.pi * radius * slopes * rule_weights, dual_vectors=dual, points=points, normals=normals,
        reference_points=t, element_entities=film_edges, parent_elements=solid, outer_elements=outer,
        azimuthal_order=int(azimuthal_order), wavenumber=azimuthal_order / radius if azimuthal_order else None, held=held,
        edge_lengths=slopes @ rule_weights, forward=forward, free_surface=free_surface, curvatures=curvatures,
        links=volume_links(mesh.triangles, filled_elements, entities, mesh.n_points))
