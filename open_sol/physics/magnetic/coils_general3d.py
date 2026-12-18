"""Coils of any shape on tetrahedra (path 'computed' of the 3D coil features): the winding's current direction from a
current-flow problem between terminals inside the model, then T per ampere (Nedelec-1 edge dofs, curl T = turns e /
A exactly in the discrete sense) for every 3D tetrahedron solver (magnetostatics_3d, magnetic_fields_ac_3d,
magnetic_fields_transient_3d), which take it in place of the axis coil's coils3d ramp. Host numpy / scipy.

Terminals: 'cut' (a closed winding: helix closed on itself, saddle, racetrack, ring; the interior winding faces
between elements whose centroids straddle the plane cut_axis = cut_position form the gap; cut_side picks the crossing
when the plane cuts the winding more than once; the current crosses it towards +cut_axis) or 'window_face' (both
winding ends on one window side, e.g. a half coil on an antisymmetry plane: the current enters through the end
further along cut_side and leaves through the other).

Flow: lowest-order mixed (Raviart-Thomas face fluxes q, P0 potential) on the winding elements, one KKT solve
[M B^T c; B 0 0; c^T 0 0] (M the RT0 mass, B the element divergences, c the signed terminal faces, c . q = turns):
'resistive' = the conduction flow of a uniform conductor; 'uniform' (default, a stranded winding) re-solves with the
load M q* of the target J* = (turns / A) e (e the resistive direction per element, A = sqrt(V turns^2 / q.M q) the mean
cross-section): the div-free q closest to a uniform |J| (same factor). q is div-free per element to round-off.

T: C T = q on the faces of a support S (window elements inside the winding's bounding box + SUPPORT_MARGIN element
sizes), C the face-edge incidence (circulation a -> b -> c of the ascending face nodes), T = 0 on the edges of S's
boundary faces (the terminal side excepted in 'window_face' mode: n x T is free there, the side must be an insulation
face: the load int T . curl W / grad v then has no boundary term; open_terminal gives the faces each solver checks at
build), tree gauge (spanning tree of the free edges with the fixed edges contracted, scipy minimum_spanning_tree), the
cotree values from the SPD normal equations C^T C (one host SuperLU); residual max |C T - q| <= RESIDUAL_TOLERANCE
max |q| or ValueError (a support with a handle)."""
import math
from dataclasses import dataclass

import numpy as np

COIL_PATHS = ('axis', 'computed')            # 3D coil feature 'path': coils3d ramp / this module
TERMINALS = ('cut', 'window_face')
DISTRIBUTIONS = ('uniform', 'resistive')
CUT_SIDES = ('auto', '+x', '-x', '+y', '-y', '+z', '-z')
WINDOW_SIDES = ('x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_lo', 'z_hi')
SUPPORT_MARGIN = 2.0        # support S beyond the winding's bounding box, in winding element sizes (6 V)^(1/3)
RESIDUAL_TOLERANCE = 1e-9   # max |C T - q| / max |q| accepted for T
PATCH_TIE_RTOL = 1e-9       # x the extent of all patches: two patches this close along cut_side are a tie
_AXES = 'xyz'
# local edges (elements3d.LOCAL_EDGES order) of face k (opposite local node k; nodes ascending a < b < c): ab, ac, bc
_FACE_EDGES = np.array([[3, 4, 5], [1, 2, 5], [0, 2, 4], [0, 1, 3]])
_FACE_NODES = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])


@dataclass(frozen=True)
class CoilPath:
    """Terminals of a computed coil path (module header): terminal 'cut' / 'window_face', cut_axis and cut_position
    [m] (cut), cut_side ('auto' or '+x' ... '-z': the crossing / input end further along it), terminal_face (a window
    side, window_face) and distribution 'uniform' / 'resistive'."""
    terminal: str = 'cut'
    cut_axis: str = 'z'
    cut_position: float = 0.0
    cut_side: str = 'auto'
    terminal_face: str = 'x_lo'
    distribution: str = 'uniform'

    def check(self, label) -> None:
        """ValueError for an unknown choice or a cut_side along the cut axis."""
        for name, value, choices in (('terminal', self.terminal, TERMINALS), ('cut_axis', self.cut_axis, _AXES),
                                     ('cut_side', self.cut_side, CUT_SIDES),
                                     ('terminal_face', self.terminal_face, WINDOW_SIDES),
                                     ('distribution', self.distribution, DISTRIBUTIONS)):
            if value not in choices:
                raise ValueError(f'{label}: {name} must be one of {tuple(choices)}, got {value!r}')
        if not math.isfinite(self.cut_position):
            raise ValueError(f'{label}: cut_position must be finite, got {self.cut_position}')
        if self.terminal == 'cut' and self.cut_side != 'auto' and self.cut_side[1] == self.cut_axis:
            raise ValueError(f"{label}: cut_side {self.cut_side!r} runs along the cut axis; it picks one crossing of "
                             'the cut plane by a coordinate in the plane')
        if self.terminal == 'window_face' and self.cut_side == 'auto':
            raise ValueError(f"{label}: terminal 'window_face' needs cut_side (the input end is the one further along "
                             'it), not auto')


def coil_path(values):
    """CoilPath of a 3D coil feature's values when its path is 'computed', else None (the axis ramp)."""
    if values.get('path', 'axis') != 'computed':
        return None
    return CoilPath(values['terminal'], values['cut_axis'], float(values['cut_position']), values['cut_side'],
                    values['terminal_face'], values['distribution'])


def coil_path_params() -> tuple:
    """The 3D coil features' path Params (after their own): path 'axis' (coils3d ramp) or 'computed' (this module;
    tetrahedra only) and the terminal settings, visible with 'computed'."""
    from ...model.schema import Param
    computed = (('path', ('computed',)),)
    return (
        Param('path', 'choice', 'axis', label='Current path', choices=COIL_PATHS,
              choice_labels=(('axis', 'Around the axis'), ('computed', 'Computed (any shape)')),
              help="'axis': the winding circles the coil axis (closed around a hole in every section normal to it); "
                   "'computed' (tetrahedra): any winding shape (helix, saddle, racetrack, ring), the current "
                   'direction from a current-flow solve between terminals inside the model (coils_general3d.py); '
                   'axis is then unused and the current sign follows the terminals.',
              tip='How the current direction in the winding is found: around the coil axis, or computed for a '
                  'winding of any shape.'),
        Param('terminal', 'choice', 'cut', label='Terminals', choices=TERMINALS, visible_if=computed,
              choice_labels=(('cut', 'Cut through a closed winding'), ('window_face', 'Both ends on a window side')),
              help="'cut': a closed winding, fed across the plane cut_axis = cut_position (the current crosses it "
                   "towards +cut_axis); 'window_face': both winding ends on terminal_face, e.g. a half coil on an "
                   'antisymmetry (insulation) plane; the current enters at the end further along cut_side.',
              tip='Where the current is fed into the winding.'),
        Param('cut_axis', 'choice', 'z', label='Cut normal', choices=tuple(_AXES), visible_if=computed,
              help="Normal of the cut plane (terminal 'cut').", tip='Axis normal to the feeding cut.'),
        Param('cut_position', 'float', 0.0, label='Cut position', unit='m', visible_if=computed,
              help="Coordinate of the cut plane along cut_axis (terminal 'cut'); it must cross the whole winding "
                   'section there.',
              tip='Position of the feeding cut along its normal.'),
        Param('cut_side', 'choice', 'auto', label='Feed side', choices=CUT_SIDES, visible_if=computed,
              help="'cut': which crossing of the plane is the gap when it cuts the winding more than once (the one "
                   "furthest along this direction; 'auto' = the only one); 'window_face': the input end.",
              tip='Picks the feeding crossing (or input end) by its position.'),
        Param('terminal_face', 'choice', 'x_lo', label='Terminal side', choices=WINDOW_SIDES, visible_if=computed,
              help="Window side holding both winding ends (terminal 'window_face'); an insulation / antisymmetry "
                   'face (the current crosses it).',
              tip='Domain side where both ends of the winding lie.'),
        Param('distribution', 'choice', 'uniform', label='Current distribution', choices=DISTRIBUTIONS,
              visible_if=computed,
              help="'uniform': |J| = turns I / section, as a stranded winding (default); 'resistive': the flow of a "
                   'uniform solid conductor (crowding to the inner side of bends).',
              tip='How the current spreads over the winding section.'),
    )


def coil_per_ampere(mesh, winding, axis, turns, label, locate, path=None) -> tuple:
    """(Nedelec-1 T per ampere (n_edges,), axial length [m]; nan for a computed path) of a coil on a host bool
    window-element mask: coils3d's axis ramp (path None) or the computed path."""
    if path is None:
        from .coils3d import coil_edge_drive_per_ampere
        return coil_edge_drive_per_ampere(mesh, winding, axis, turns, label, locate)
    return computed_coil_per_ampere(mesh, winding, turns, path, label), math.nan


def open_terminal(mesh, per_ampere, path):
    """(terminal side, int64 mesh faces of it with a nonzero T per ampere on an edge) of a 'window_face' path, else
    None: n x T is free and nonzero on those faces, so each solver must find them insulation at build (module
    header; ValueError there otherwise)."""
    if path is None or path.terminal != 'window_face':
        return None
    from ...fem.mesh3d import window_faces
    side = window_faces(mesh, path.terminal_face)
    n = np.int64(mesh.n_points)
    nodes = mesh.edges[np.flatnonzero(per_ampere)].astype(np.int64)   # lower node first
    corners = mesh.faces[side].astype(np.int64)                         # ascending
    keys = corners[:, [0, 0, 1]] * n + corners[:, [1, 2, 2]]            # ab, ac, bc
    return path.terminal_face, side[np.isin(keys, nodes[:, 0] * n + nodes[:, 1]).any(axis=1)]


def _centroids(mesh, elements):
    return mesh.points[mesh.tets[elements]].mean(axis=1)


def _component_labels(edge_rows):
    """Connected components (labels, count) of faces given their edges (n, 3) (faces sharing an edge connect)."""
    import scipy.sparse
    from scipy.sparse.csgraph import connected_components
    n = edge_rows.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int64), 0
    _, edge_index = np.unique(edge_rows.ravel(), return_inverse=True)
    incidence = scipy.sparse.csr_matrix((np.ones(3 * n), (np.repeat(np.arange(n), 3), edge_index)))
    count, labels = connected_components(incidence @ incidence.T, directed=False)
    return labels, count


def _rim_edges(edge_rows):
    """Edges used by exactly one of the faces (n, 3): the rim of a face patch."""
    edges, counts = np.unique(edge_rows.ravel(), return_counts=True)
    return edges[counts == 1]


def _pick_component(labels, count, centres, side, label, what):
    """The component index of the patches (labels over faces with centres (n, 3)) along `side` ('auto': the only
    one)."""
    if count == 0:
        raise ValueError(f'{label}: {what} selects no winding face')
    if side == 'auto':
        if count != 1:
            raise ValueError(f'{label}: {what} crosses the winding {count} times: set cut_side to pick one crossing')
        return 0
    axis = _AXES.index(side[1])
    means = np.array([centres[labels == k, axis].mean() for k in range(count)])
    order = np.argsort(means)
    pick, neighbour = (order[-1], order[-2:][0]) if side[0] == '+' else (order[0], order[:2][-1])
    if count > 1 and abs(means[pick] - means[neighbour]) <= PATCH_TIE_RTOL * np.ptp(centres, axis=0).max():
        raise ValueError(f'{label}: two patches on {what} lie at the same {side[1]}: cut_side cannot tell them apart')
    return int(pick)


def computed_coil_per_ampere(mesh, winding, turns, path, label) -> np.ndarray:
    """Nedelec-1 T per ampere (n_edges,) of a coil of `turns` on the host bool winding elements (window elements
    only), terminals and distribution by `path` (CoilPath; module header). ValueError for an empty or disconnected
    winding, a missing or ambiguous terminal, a partial cut or an unsolvable T."""
    path.check(label)
    winding = np.asarray(winding, dtype=bool).reshape(-1)
    elements = np.flatnonzero(winding)
    if elements.size == 0:
        raise ValueError(f'{label} selects no window element')
    window = mesh.window_elements()
    faces, fluxes = _winding_fluxes(mesh, winding, elements, int(turns), path, label)
    return _edge_values(mesh, window, elements, faces, fluxes, path, label)


def _winding_fluxes(mesh, winding, elements, turns, path, label):
    """(faces, fluxes oriented face_elements[:, 0] -> [:, 1] per ampere) of the winding's div-free current."""
    import scipy.sparse
    from scipy.sparse.csgraph import connected_components
    element_faces = mesh.element_faces[elements].astype(np.int64)            # (m, 4)
    owners = mesh.face_elements[element_faces].astype(np.int64)              # (m, 4, 2)
    sign = np.where(owners[..., 0] == elements[:, None], 1.0, -1.0)          # outward = sign x q
    other = np.where(sign > 0.0, owners[..., 1], owners[..., 0])
    inner = (other >= 0) & winding[np.maximum(other, 0)]
    m = elements.size
    position = np.full(winding.size, -1, dtype=np.int64)
    position[elements] = np.arange(m)
    pairs = np.flatnonzero(inner.ravel())
    first = np.repeat(np.arange(m), 4)[pairs]
    second = position[other.ravel()[pairs]]
    count, _ = connected_components(scipy.sparse.csr_matrix((np.ones(pairs.size), (first, second)), shape=(m, m)),
                                    directed=False)
    if count != 1:
        raise ValueError(f'{label}: the winding falls into {count} pieces (elements joined by faces): a computed '
                         'coil path needs one connected winding')
    centroids = _centroids(mesh, elements)
    edge_rows = mesh.element_edges[elements][:, _FACE_EDGES].astype(np.int64)   # (m, 4, 3)
    if path.terminal == 'cut':
        axis = _AXES.index(path.cut_axis)
        below = centroids[:, axis] < path.cut_position
        other_below = np.zeros_like(below[:, None].repeat(4, axis=1))
        other_below[inner] = (mesh.points[mesh.tets[other[inner]]].mean(axis=1)[:, axis] < path.cut_position)
        straddle = inner & (below[:, None] != other_below)
        # each straddling face is seen from both owners: keep the owner-0 view (sign +1)
        rows, columns = np.nonzero(straddle & (sign > 0.0))
        cut_faces = element_faces[rows, columns]
        labels, n_parts = _component_labels(edge_rows[rows, columns])
        face_centres = mesh.points[mesh.faces[cut_faces]].mean(axis=1)
        pick = _pick_component(labels, n_parts, face_centres, path.cut_side, label,
                               f'the cut plane {path.cut_axis} = {path.cut_position:.6g} m')
        chosen = labels == pick
        boundary_edges = edge_rows[~inner].ravel()   # edges of the winding's outer faces
        rim = _rim_edges(edge_rows[rows, columns][chosen])
        if not np.isin(rim, boundary_edges).all():
            raise ValueError(f'{label}: the cut plane {path.cut_axis} = {path.cut_position:.6g} m cuts the winding '
                             'only partly there (the gap must span its whole cross-section): move cut_position')
        terminal_faces = cut_faces[chosen]
        # flux owner0 -> owner1 counts towards +axis when owner 0 lies below the plane
        terminal_weights = np.where(below[rows[chosen]], 1.0, -1.0)
        open_faces = np.zeros(0, dtype=np.int64)
    else:
        from ...fem.mesh3d import window_faces
        side = window_faces(mesh, path.terminal_face)
        on_side = ~inner & np.isin(element_faces, side)
        rows, columns = np.nonzero(on_side)
        side_faces = element_faces[rows, columns]
        labels, n_parts = _component_labels(edge_rows[rows, columns])
        if n_parts != 2:
            raise ValueError(f"{label}: the winding meets the window side {path.terminal_face} in {n_parts} patches; "
                             "terminal 'window_face' needs exactly two (its two ends)")
        face_centres = mesh.points[mesh.faces[side_faces]].mean(axis=1)
        pick = _pick_component(labels, n_parts, face_centres, path.cut_side, label,
                               f'the window side {path.terminal_face}')
        chosen = labels == pick
        terminal_faces = side_faces[chosen]
        terminal_weights = -sign[rows[chosen], columns[chosen]]   # inward flux of the input end
        open_faces = side_faces   # both ends carry flux
    # unknown faces: interior winding faces and the open terminal faces
    unknown_faces, local = np.unique(np.concatenate([element_faces[inner], open_faces]), return_inverse=True)
    index = np.full(element_faces.shape, -1, dtype=np.int64)
    index[inner] = local[:int(inner.sum())]
    if open_faces.size:
        index[rows, columns] = local[int(inner.sum()):]
    n_faces = unknown_faces.size
    points = mesh.points[mesh.tets[elements]]                    # (m, 4, 3)
    offsets = points - centroids[:, None, :]
    gram = np.einsum('mic,mjc->mij', offsets, offsets)
    volume = np.abs(np.linalg.det(points[:, 1:] - points[:, :1])) / 6.0
    trace = np.trace(gram, axis1=1, axis2=2)
    local_mass = ((trace[:, None, None] + 20.0 * gram) / (180.0 * volume[:, None, None])
                  * sign[:, :, None] * sign[:, None, :])
    valid = index >= 0
    pair = valid[:, :, None] & valid[:, None, :]
    mass = scipy.sparse.csr_matrix((local_mass[pair], (np.broadcast_to(index[:, :, None], pair.shape)[pair],
                                                       np.broadcast_to(index[:, None, :], pair.shape)[pair])),
                                   shape=(n_faces, n_faces))
    divergence_rows = np.broadcast_to(np.arange(m)[:, None], index.shape)
    divergence = scipy.sparse.csr_matrix((sign[valid], (divergence_rows[valid], index[valid])), shape=(m, n_faces))
    if path.terminal == 'cut':
        divergence = divergence[:-1]   # the rows sum to zero without boundary flux: one is redundant
    constraint = np.zeros(n_faces)
    np.add.at(constraint, np.searchsorted(unknown_faces, terminal_faces), terminal_weights)
    n_div = divergence.shape[0]
    kkt = scipy.sparse.bmat([[mass, divergence.T, scipy.sparse.csr_matrix(constraint[:, None])],
                             [divergence, None, None],
                             [scipy.sparse.csr_matrix(constraint[None, :]), None, None]], format='csc')
    rhs = np.zeros(n_faces + n_div + 1)
    rhs[-1] = turns
    solve = _factor(kkt, label, 'the winding current-flow system')
    flux = solve(rhs)[:n_faces]
    if path.distribution == 'uniform':
        element_flux = np.where(valid, flux[np.maximum(index, 0)], 0.0) * sign   # outward fluxes (m, 4)
        # J at the centroid: sum_i outward_i (c - p_i) / (3 V)
        density = -np.einsum('mi,mic->mc', element_flux, offsets) / (3.0 * volume[:, None])
        magnitude = np.linalg.norm(density, axis=1)
        if not (magnitude > 0.0).all():
            raise ValueError(f'{label}: the current-flow solution vanishes in {int((magnitude <= 0.0).sum())} winding '
                             "elements (a dead-end branch): use distribution 'resistive' or trim the winding")
        energy = float(flux @ (mass @ flux))
        section = math.sqrt(float(volume.sum()) * turns ** 2 / energy)
        target = density / magnitude[:, None] * (turns / section)
        # load int phi_i . J* = sign_i J* . (c - p_i) / 3 per element face
        local_load = -sign * np.einsum('mc,mic->mi', target, offsets) / 3.0
        load = np.zeros(n_faces)
        np.add.at(load, index[valid], local_load[valid])
        rhs[:n_faces] = load
        flux = solve(rhs)[:n_faces]
    divergence_check = np.abs(divergence @ flux).max(initial=0.0)
    if not divergence_check <= RESIDUAL_TOLERANCE * max(np.abs(flux).max(), 1.0):
        raise ValueError(f'{label}: the winding current is not divergence-free ({divergence_check:.3g}): the flow '
                         'system is singular (check the terminals)')
    return unknown_faces, flux


def _factor(matrix, label, what):
    """Solve function of a host SuperLU of `matrix` (CSC) at SUPERLU_BLAS_THREADS; ValueError when singular."""
    import scipy.sparse.linalg
    from ...solvers.host_direct import limited_blas_threads
    from ...solvers.sparse_direct import SUPERLU_BLAS_THREADS, superlu_solve
    try:
        with limited_blas_threads(SUPERLU_BLAS_THREADS):
            lu = scipy.sparse.linalg.splu(matrix.tocsc())
    except RuntimeError as error:
        raise ValueError(f'{label}: {what} is singular ({error}): check the winding and its terminals') from None
    return lambda rhs: superlu_solve(lu, rhs)


def _edge_values(mesh, window, elements, winding_faces, winding_fluxes, path, label) -> np.ndarray:
    """T (n_edges,) with C T = the winding face fluxes on the support S (module header)."""
    import scipy.sparse
    from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
    corners = mesh.points[mesh.tets[elements]]
    volume = np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])) / 6.0
    margin = SUPPORT_MARGIN * float(np.cbrt(6.0 * volume.max()))
    low, high = corners.reshape(-1, 3).min(axis=0) - margin, corners.reshape(-1, 3).max(axis=0) + margin
    window_elements = np.flatnonzero(window)
    centres = _centroids(mesh, window_elements)
    support = window_elements[((centres >= low) & (centres <= high)).all(axis=1)]
    support = np.union1d(support, elements)
    in_support = np.zeros(window.size, dtype=bool)
    in_support[support] = True
    element_faces = mesh.element_faces[support].astype(np.int64)
    face_edges = mesh.element_edges[support][:, _FACE_EDGES].astype(np.int64)     # (s, 4, 3)
    owners = mesh.face_elements[element_faces].astype(np.int64)
    other = np.where(owners[..., 0] == support[:, None], owners[..., 1], owners[..., 0])
    boundary = (other < 0) | ~in_support[np.maximum(other, 0)]
    if path.terminal == 'window_face':
        from ...fem.mesh3d import window_faces
        boundary &= ~np.isin(element_faces, window_faces(mesh, path.terminal_face))
    faces, first = np.unique(element_faces.ravel(), return_index=True)
    edges_of_face = face_edges.reshape(-1, 3)[first]                                   # ab, ac, bc
    fixed_edges = np.unique(face_edges[boundary].ravel())
    support_edges = np.unique(face_edges.ravel())
    free_edges = np.setdiff1d(support_edges, fixed_edges, assume_unique=True)
    if free_edges.size == 0:
        raise ValueError(f'{label}: the coil support has no free edge (the winding fills the window)')
    # face fluxes in the ascending-node orientation (b - a) x (c - a)
    flux = np.zeros(faces.size)
    position = np.searchsorted(faces, winding_faces)
    if not np.array_equal(faces[np.minimum(position, faces.size - 1)], winding_faces):
        raise ValueError(f'{label}: internal error: winding faces outside the coil support')
    nodes = mesh.points[mesh.faces[winding_faces]]
    normal = np.cross(nodes[:, 1] - nodes[:, 0], nodes[:, 2] - nodes[:, 0])
    owner0 = mesh.face_elements[winding_faces, 0]
    orientation = np.sign(np.einsum('fc,fc->f', normal, nodes.mean(axis=1) - _centroids(mesh, owner0)))
    flux[position] = orientation * winding_fluxes
    # tree gauge: contract the fixed edges, span the free ones
    edge_nodes = mesh.edges.astype(np.int64)
    support_nodes, node_index = np.unique(edge_nodes[support_edges], return_inverse=True)
    node_index = node_index.reshape(-1, 2)
    n_nodes = support_nodes.size
    is_fixed = np.isin(support_edges, fixed_edges, assume_unique=True)
    fixed_pairs = node_index[is_fixed]
    contraction = scipy.sparse.csr_matrix((np.ones(fixed_pairs.shape[0]), (fixed_pairs[:, 0], fixed_pairs[:, 1])),
                                          shape=(n_nodes, n_nodes))
    _, supernode = connected_components(contraction, directed=False)
    free_pairs = supernode[node_index[~is_fixed]]
    free_ids = support_edges[~is_fixed]
    looped = free_pairs[:, 0] == free_pairs[:, 1]
    candidates = np.flatnonzero(~looped)
    ordered = np.sort(free_pairs[candidates], axis=1)
    unique_pairs, pick = np.unique(ordered, axis=0, return_index=True)
    n_super = int(supernode.max()) + 1
    graph = scipy.sparse.csr_matrix((np.ones(unique_pairs.shape[0]), (unique_pairs[:, 0], unique_pairs[:, 1])),
                                    shape=(n_super, n_super))
    tree = minimum_spanning_tree(graph).tocoo()
    tree_pairs = np.sort(np.stack([tree.row, tree.col], axis=1), axis=1)
    keys = unique_pairs[:, 0] * n_super + unique_pairs[:, 1]   # ascending (np.unique sorts the rows)
    tree_edges = free_ids[candidates[pick[np.searchsorted(keys, tree_pairs[:, 0] * n_super + tree_pairs[:, 1])]]]
    cotree = np.setdiff1d(free_ids, tree_edges, assume_unique=True)
    # incidence rows (faces with a cotree edge) x cotree columns
    column = np.full(mesh.n_edges, -1, dtype=np.int64)
    column[cotree] = np.arange(cotree.size)
    entries = column[edges_of_face]                                    # (f, 3)
    signs = np.broadcast_to(np.array([1.0, -1.0, 1.0]), entries.shape)
    used = entries >= 0
    rows = np.broadcast_to(np.arange(faces.size)[:, None], entries.shape)
    curl = scipy.sparse.csr_matrix((signs[used], (rows[used], entries[used])), shape=(faces.size, cotree.size))
    normal_matrix = (curl.T @ curl).tocsc()
    solve = _factor(normal_matrix, label, 'the coil potential (tree-gauged curl) system')
    values = solve(curl.T @ flux)
    residual = np.abs(curl @ values - flux).max()
    scale = np.abs(flux).max()
    if not residual <= RESIDUAL_TOLERANCE * scale:
        raise ValueError(f'{label}: no edge potential T reproduces the winding current on its support (residual '
                         f'{residual / scale:.3g} of the largest face flux): the support around the winding is not '
                         'simply connected or the winding touches a window side outside its terminals')
    per_ampere = np.zeros(mesh.n_edges)
    per_ampere[cotree] = values
    return per_ampere
