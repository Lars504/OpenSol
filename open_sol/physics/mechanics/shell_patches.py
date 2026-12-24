"""Shells of several patches (shell.py, features patch and joint): domains of the one parameter mesh placed in space as
flat or cylindrical pieces, and joints that tie the lines on which they meet, by shared nodes where the nodes match and
by interpolation from one line's edges where they do not. Host numpy / scipy."""
# Placement of a patch: the drawn point (x_r, y_r) goes to the origin O, the mesh x direction along e1, y along e2
# (unit, perpendicular), the normal is e3 = e1 x e2 (pressure > 0 pushes along it). With s = x - x_r, t = y - y_r:
#   flat      X = O + s e1 + t e2;
#   cylinder  X = O + R sin(s / R) e1 + t e2 + R (cos(s / R) - 1) e3, normal sin(s / R) e1 + cos(s / R) e3: x is the arc
#             length, the axis runs along e2 through O - R e3; R > 0 bends the patch away from its normal, R < 0 towards
#             it (the same formulas).
# Both keep lengths and areas. Elements in no patch stay on the surface of the physics settings ('base').
# Patches that share nodes in the drawing are one shell there: allowed where the shared line is one line in space too (a
# fold, a net unfolded into the plane), refused otherwise (check): a strip without material has to separate them. The
# facets, their normals and drilling directions come from the mapped corners, so each side of a fold has its own.
#
# Joints: all lines of a joint are one line in space. One of them is the main line (every node of the others lies on it
# within TOLERANCE x the size of the structure; of the possible ones that with the fewest nodes), the others follow:
# - a node that meets a node of the main line shares its six dofs: both get one dof-owning node (node_map, as a closed
#   seam). Classes are closed over all joints, so three plates may meet in a corner. Exact: the joint is the same as a
#   mesh that has the line once.
# - any other node hangs on the main line's edge (a, b) it lies on: u = (1 - t) u_a + t u_b for all six dofs (rotations
#   are global, so a rigid joint needs no turning), eliminated from the system: K -> E^T K E, f -> E^T f, E the
#   expansion of the dof-owning nodes to all (Ties). Every rigid motion passes, so do forces and moments (E^T conserves
#   both, the node being on the segment). The two edges coincide at the nodes only: between them they may part by O(h^2)
#   and constant stress is passed on with a local error in the row of elements at the line. It vanishes where every node
#   of the main line is a node of the other one, hence the choice of the coarser line as main line.
# Refused: hanging nodes of one joint that carry those of another (a chain: put all lines that meet there into one
# joint, or give them one element size), and hanging nodes with large_deflection, whose Newton solver knows shared nodes
# only. A line on a curved edge has its nodes on the curve and its edges on chords: such joints need matching nodes.
from dataclasses import dataclass

import numpy as np

from ...core.model_check import model_check_of

PATCH_SURFACES = ('flat', 'cylinder')
TOLERANCE = 1e-6             # x the size of the structure in space: points this close are one
_ORTHOGONAL = 1e-6           # largest |cos| of the angle between the two directions of a patch
_COMPONENTS = 6


def _vector(values, label, what) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size != 3 or not np.all(np.isfinite(values)):
        raise ValueError(f'{label}: {what} needs three finite numbers, got {values.tolist()}')
    return values


class ShellPatch:
    """One placed patch (module header): name, elements bool (n_elements,), the drawn reference point (x, y), its
    position (3,), the directions (3,) of mesh x and y in space, surface of PATCH_SURFACES, signed radius."""

    def __init__(self, name, elements, reference, origin, direction_x, direction_y, surface='flat', radius=None):
        label = f"patch '{name}'"
        if surface not in PATCH_SURFACES:
            raise ValueError(f"{label}: surface must be one of {', '.join(PATCH_SURFACES)}, got {surface!r}")
        if surface == 'cylinder' and not (radius is not None and np.isfinite(radius) and float(radius) != 0.0):
            raise ValueError(f'{label}: a cylinder needs a radius that is not 0, got {radius!r}')
        self.name, self.surface = name, surface
        self.radius = float(radius) if surface == 'cylinder' else None
        self.elements = np.asarray(elements, dtype=bool).reshape(-1)
        if not self.elements.any():
            raise ValueError(f'{label}: its domains hold no mesh element')
        self.reference = np.array([float(value) for value in reference])
        self.origin = _vector(origin, label, 'the position')
        axes = []
        for direction, axis in ((direction_x, 'x'), (direction_y, 'y')):
            direction = _vector(direction, label, f'the direction of {axis}')
            length = float(np.linalg.norm(direction))
            if not length > 0.0:
                raise ValueError(f'{label}: the direction of {axis} is zero')
            axes.append(direction / length)
        cosine = float(axes[0] @ axes[1])
        if abs(cosine) > _ORTHOGONAL:
            raise ValueError(f'{label}: the directions of x and y must be perpendicular (a patch is placed, not '
                             f'sheared); the angle between them is {np.degrees(np.arccos(np.clip(cosine, -1, 1))):.6g} '
                             'degrees')
        axes[1] = axes[1] - cosine * axes[0]
        axes[1] /= np.linalg.norm(axes[1])
        self.axes = np.stack([axes[0], axes[1], np.cross(axes[0], axes[1])])   # rows e1, e2, e3

    def _angle(self, points):
        return (points[..., 0] - self.reference[0]) / self.radius

    def positions(self, points) -> np.ndarray:
        """(..., 3) places in space of drawn points (..., 2)."""
        along, up = points[..., 0] - self.reference[0], points[..., 1] - self.reference[1]
        if self.surface == 'flat':
            local = np.stack([along, up, np.zeros_like(along)], axis=-1)
        else:
            angle = self._angle(points)
            local = np.stack([self.radius * np.sin(angle), up, self.radius * (np.cos(angle) - 1.0)], axis=-1)
        return self.origin + local @ self.axes

    def frames(self, points) -> tuple:
        """(tangent along x, tangent along y, normal), each (..., 3), at drawn points (..., 2)."""
        shape = (*points.shape[:-1], 3)
        first, second, normal = (np.broadcast_to(axis, shape) for axis in self.axes)
        if self.surface == 'cylinder':
            angle = self._angle(points)[..., None]
            first, normal = (np.cos(angle) * first - np.sin(angle) * normal,
                             np.sin(angle) * first + np.cos(angle) * normal)
        return first, second, normal


@dataclass(frozen=True, eq=False)
class Joint:
    """A joint as given: its name and the lines ((line name, node pairs (k, 2) of its mesh edges), ...)."""
    name: str
    lines: tuple


class Ties:
    """Hanging nodes (k,) of the non-matching joints, their main-line nodes (k, 2) and weights (k, 2), all dof-owning
    nodes; no main-line node hangs. matrix: E (n_dofs, n_dofs) of the module header, 0 columns on hanging dofs."""

    def __init__(self, nodes, masters, weights, n_points):
        import scipy.sparse
        self.nodes, self.masters, self.weights = nodes, masters, weights
        held = np.arange(_COMPONENTS)
        rows = _COMPONENTS * nodes[:, None, None] + held[None, None, :]
        columns = _COMPONENTS * masters[:, :, None] + held[None, None, :]
        n_dofs = _COMPONENTS * n_points
        own = np.ones(n_points, dtype=bool)
        own[nodes] = False
        kept = np.flatnonzero(np.repeat(own, _COMPONENTS))
        shape = columns.shape
        self.matrix = scipy.sparse.csr_matrix(
            (np.concatenate([np.ones(kept.size), np.broadcast_to(weights[:, :, None], shape).ravel()]),
             (np.concatenate([kept, np.broadcast_to(rows, shape).ravel()]), np.concatenate([kept, columns.ravel()]))),
            shape=(n_dofs, n_dofs))
        self.transposed = self.matrix.T.tocsr()

    def reduce_matrix(self, matrix):
        """E^T A E as CSR."""
        return (self.transposed @ matrix @ self.matrix).tocsr()

    def reduce_vector(self, vector) -> np.ndarray:
        """E^T f."""
        return self.transposed @ vector

    def expand(self, nodal) -> None:
        """Write the hanging nodes' rows of nodal values (n_points, c) in place."""
        nodal[self.nodes] = np.einsum('ka,kac->kc', self.weights, nodal[self.masters])


def _on_segments(points, starts, ends) -> tuple:
    """(distance, segment, t) (k,) of the nearest point on the segments (n, 3) of each point (k, 3)."""
    direction = ends - starts
    square = np.einsum('ni,ni->n', direction, direction)
    along = np.clip((points @ direction.T - np.einsum('ni,ni->n', starts, direction)) / square, 0.0, 1.0)
    foot = starts[None] + along[:, :, None] * direction[None]
    distance = np.linalg.norm(points[:, None] - foot, axis=2)
    nearest = np.argmin(distance, axis=1)
    rows = np.arange(len(points))
    return distance[rows, nearest], nearest, along[rows, nearest]


def _place(point) -> str:
    return '(' + ', '.join(f'{value:.6g}' for value in point) + ') m'


class ShellStructure:
    """The placed patches and joints of one shell (module header): node positions xyz, frames tangent_x, tangent_y,
    normals (n_points, 3) (a node of several patches: those of the first one), node_map and ties. Constructed before
    the shell's features apply, checked against its elements at every assembly (check)."""

    def __init__(self, label, mesh, base, node_map, patches, joints, large_deflection):
        """base: (xyz, tangent_x, tangent_y, normals) of every node on the surface of the settings; node_map: the
        closed seam's (n_points,)."""
        self.label, self.patches, self.joints = label, tuple(patches), tuple(joints)
        self.drawn = np.asarray(mesh.points, dtype=np.float64)
        self.corners = mesh.triangles[:, :3].astype(np.int64)
        self.edge_elements = mesh.edge_elements
        self.n_points = len(self.drawn)
        self._base = base
        self.xyz, self.tangent_x, self.tangent_y, self.normals = (np.array(values) for values in base)
        self.element_patch = np.full(len(self.corners), -1, dtype=np.int64)
        for index, patch in enumerate(self.patches):
            taken = self.element_patch[patch.elements]
            if np.any(taken >= 0):
                other = self.patches[int(taken[taken >= 0][0])].name
                raise ValueError(f"{label}: patches '{other}' and '{patch.name}' hold the same drawn elements")
            self.element_patch[patch.elements] = index
        for index in reversed(range(len(self.patches))):   # the first patch of the list wins a shared node
            nodes = np.unique(self.corners[self.element_patch == index])
            self.xyz[nodes] = self.patches[index].positions(self.drawn[nodes])
            self.tangent_x[nodes], self.tangent_y[nodes], self.normals[nodes] = self.patches[index].frames(
                self.drawn[nodes])
        moved = np.flatnonzero(node_map != np.arange(self.n_points))
        on_patches = np.unique(self.corners[self.element_patch >= 0])
        if np.intersect1d(on_patches, np.concatenate([moved, node_map[moved]])).size:
            raise ValueError(f'{label}: a patch reaches the closed seam (x_lo or x_hi), whose sides coincide only on '
                             'the surface of the settings: draw the patch away from those faces, or switch closed_seam '
                             'off and join the two ends with a joint')
        self.node_map, self.ties = node_map, None
        self.loose_pairs = np.zeros((0, 2), dtype=np.int64)   # edges (dof-owning nodes) of the joints with ties
        self.notes = []
        if self.joints:
            self._join(large_deflection)

    # --- joints ---------------------------------------------------------------------

    def _joint_size(self) -> float:
        nodes = np.unique(np.concatenate([pairs.ravel() for joint in self.joints for _, pairs in joint.lines]))
        points = np.concatenate([self.xyz[nodes], self.xyz[np.unique(self.corners[self.element_patch >= 0])]])
        return float(np.linalg.norm(np.ptp(points, axis=0)))

    def _join(self, large_deflection):
        """node_map and ties of all joints."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        tolerance = TOLERANCE * self._joint_size()
        shared, hanging, loose = [], [], []
        for joint in self.joints:
            matches, ties = self._follow(joint, tolerance)
            shared.append(matches)
            total = len(np.unique(matches[:, 0])) + len(ties[0])
            self.notes.append(f"{self.label}: joint '{joint.name}': {total - len(ties[0])} of {total} nodes share a "
                              'node of the main line' + (f', {len(ties[0])} are interpolated along it'
                                                         if len(ties[0]) else ''))
            if len(ties[0]):
                if large_deflection:
                    raise ValueError(
                        f"{self.label}: joint '{joint.name}': {len(ties[0])} of {total} nodes do not meet a node of "
                        'the other line, which large_deflection needs: give the lines the same length and element size '
                        '(a uniform mesh, no refinement at one of them)')
                hanging.append((joint.name, *ties))
                loose += [pairs for _, pairs in joint.lines]
        links = np.concatenate([np.stack([np.arange(self.n_points), self.node_map], axis=1), *shared])
        graph = coo_matrix((np.ones(len(links), dtype=np.int8), (links[:, 0], links[:, 1])),
                           shape=(self.n_points, self.n_points))
        _, group = connected_components(graph, directed=False)
        self.node_map = np.unique(group, return_index=True)[1][group].astype(np.int64)   # the lowest node of each class
        if hanging:
            self._tie(hanging)
            self.loose_pairs = self.node_map[np.concatenate(loose)]

    def _follow(self, joint, tolerance) -> tuple:
        """((node, main node) (k, 2) of the matching nodes, (nodes, masters (j, 2), weights (j, 2)) of the others) of
        one joint, for the main line of the module header."""
        from scipy.spatial import cKDTree
        lines = [(name, pairs, np.unique(pairs)) for name, pairs in joint.lines]
        if len(lines) < 2:
            raise ValueError(f"{self.label}: joint '{joint.name}' needs at least two lines, got {len(lines)}")
        for name, _, nodes in lines:
            if not nodes.size:
                raise ValueError(f"{self.label}: joint '{joint.name}': '{name}' has no mesh edge (it lies outside the "
                                 'drawing)')
        best = None
        for index in sorted(range(len(lines)), key=lambda number: len(lines[number][2])):
            name, pairs, _ = lines[index]
            starts, ends = self.xyz[pairs[:, 0]], self.xyz[pairs[:, 1]]
            found, worst = {}, (0.0, '', 0)
            for other, (other_name, _, nodes) in enumerate(lines):
                if other != index:
                    found[other] = _on_segments(self.xyz[nodes], starts, ends)
                    far = int(np.argmax(found[other][0]))
                    worst = max(worst, (float(found[other][0][far]), other_name, int(nodes[far])))
            if best is None or worst[0] < best[0][0]:
                best = worst, index, found
            if worst[0] <= tolerance:
                break
        worst, index, found = best
        main, pairs, main_nodes = lines[index]
        if worst[0] > tolerance:
            raise ValueError(
                f"{self.label}: joint '{joint.name}': the lines are not one line in space: '{worst[1]}' is up to "
                f"{worst[0]:.6g} m away from '{main}', at {_place(self.xyz[worst[2]])} (allowed: {tolerance:.3g} m). "
                "Check the position and directions of the patches (fields 'position_x', 'position_y', 'position_z'); "
                'one line must cover the others, and lines on curved edges need the same element size')
        tree = cKDTree(self.xyz[main_nodes])
        matches, nodes_left, masters, weights = [], [], [], []
        for other, (_, segment, along) in found.items():
            nodes = lines[other][2]
            near = tree.query_ball_point(self.xyz[nodes], tolerance)
            count = np.array([len(hits) for hits in near])
            for node, hits in zip(nodes, near):
                matches += [(node, main_nodes[hit]) for hit in hits]
            loose = (count == 0) & ~np.isin(nodes, main_nodes)
            nodes_left.append(nodes[loose])
            masters.append(pairs[segment[loose]])
            weights.append(np.stack([1.0 - along[loose], along[loose]], axis=1))
        return (np.array(matches, dtype=np.int64).reshape(-1, 2),
                (np.concatenate(nodes_left), np.concatenate(masters), np.concatenate(weights)))

    def _tie(self, hanging):
        """ties of the hanging nodes [(joint name, nodes, masters, weights)], each class once; chains refused."""
        names = np.concatenate([np.full(len(nodes), number) for number, (_, nodes, _, _) in enumerate(hanging)])
        nodes = self.node_map[np.concatenate([entry[1] for entry in hanging])]
        masters = self.node_map[np.concatenate([entry[2] for entry in hanging])]
        weights = np.concatenate([entry[3] for entry in hanging])
        own, first, row = np.unique(nodes, return_index=True, return_inverse=True)
        chained = np.isin(masters.ravel(), own).reshape(-1, 2).any(axis=1)
        same = first[row.reshape(-1)]   # a class met twice at one place of one edge (the closed end of a tube) is fine
        twice = np.any(masters != masters[same], axis=1) | np.any(np.abs(weights - weights[same]) > 1e-9, axis=1)
        if chained.any() or twice.any():
            wrong = int(np.flatnonzero(chained | twice)[0])
            raise ValueError(
                f"{self.label}: joint '{hanging[names[wrong]][0]}': the node at {_place(self.xyz[nodes[wrong]])} "
                'hangs between nodes of a line that another joint interpolates as well, a chain the joints do not '
                'resolve: put all lines that meet there into one joint, or give the lines the same length and '
                'element size so that their nodes meet')
        self.ties = Ties(own, masters[first], weights[first], self.n_points)

    # --- checks at the assembly --------------------------------------------------------

    def _name(self, index) -> str:
        return f"patch '{self.patches[index].name}'" if index >= 0 else 'the surface of the settings (no patch)'

    def check(self, elements, domain) -> None:
        """The shell elements (m,) against the placement: ValueError where pieces that share nodes in the drawing are
        apart in space or a joint line has no shell; a warning for nodes that coincide without a joint."""
        from scipy.spatial import cKDTree
        corners, piece = self.corners[elements], self.element_patch[elements]
        used = np.unique(corners)
        size = float(np.linalg.norm(np.ptp(self.xyz[used], axis=0)))
        for index in np.unique(piece):
            nodes = np.unique(corners[piece == index])
            places = (self._base[0][nodes] if index < 0 else self.patches[index].positions(self.drawn[nodes]))
            gap = np.linalg.norm(places - self.xyz[nodes], axis=1)
            if gap.max(initial=0.0) > TOLERANCE * size:
                far = int(np.argmax(gap))
                others = np.unique(piece[np.any(corners == nodes[far], axis=1)])
                other = int(others[others != index][0]) if np.any(others != index) else -1
                x, y = self.drawn[nodes[far]]
                raise ValueError(
                    f'{self.label}: {self._name(index)} and {self._name(other)} touch in the drawing at ({x:.6g}, '
                    f'{y:.6g}) m but are {gap[far]:.6g} m apart there in space: leave a gap without material between '
                    'them in the drawing (and join them with a joint feature where they meet), or place them so that '
                    'the shared line is a fold')
        is_used = np.zeros(self.n_points, dtype=bool)
        is_used[used] = True
        for joint in self.joints:
            for name, pairs in joint.lines:
                bare = ~is_used[pairs].all(axis=1)
                if bare.any():
                    x, y = self.drawn[pairs[bare][0, 0]]
                    raise ValueError(f"{self.label}: joint '{joint.name}': the line '{name}' leaves the shell at "
                                     f'({x:.6g}, {y:.6g}) m of the drawing (no material there): draw it along the '
                                     'edge of the patch only')
        owners = self.node_map[used]
        close = cKDTree(self.xyz[used]).query_pairs(TOLERANCE * size, output_type='ndarray')
        if len(close):
            first, second = owners[close[:, 0]], owners[close[:, 1]]
            apart = first != second
            if self.ties is not None:   # nodes of two lines hanging at the same place of the main line are joined by it
                apart &= ~(np.isin(first, self.ties.nodes) & np.isin(second, self.ties.nodes))
            if np.count_nonzero(apart) > 1:
                spot = _place(self.xyz[first[apart][0]])
                model_check_of(domain).warn(
                    f'{self.label}: {np.count_nonzero(apart)} pairs of nodes of the shell coincide in space without a '
                    f'joint, e.g. at {spot}', 'the pieces pass through or slide along each other there: add a joint '
                    'feature on the lines on which they meet', key=(self.label, 'unjoined'))

    def tie_corners(self) -> np.ndarray:
        """(k, 3) node triples that connect each hanging node with its main line (rigid-motion check)."""
        return np.concatenate([self.ties.nodes[:, None], self.ties.masters], axis=1)

    def corner_normals(self, elements) -> np.ndarray:
        """(m, 3, 3) surface normals at the corners of each element, of its own patch."""
        corners, piece = self.corners[elements], self.element_patch[elements]
        normals = self._base[3][corners]
        for index in np.unique(piece[piece >= 0]):
            mine = piece == index
            normals[mine] = self.patches[index].frames(self.drawn[corners[mine]])[2]
        return normals

    def face_groups(self, edge_ids, edges, elements, along_x) -> list:
        """[(nodes, tangents (n, 3))] per patch of the outer-face edges beside a shell element; tangents of mesh x
        (along_x) or y."""
        edge_ids = np.asarray(edge_ids, dtype=np.int64)
        beside = self.edge_elements[edge_ids, 0]
        shell = np.isin(beside, elements)
        groups = []
        for index in np.unique(self.element_patch[beside[shell]]):
            nodes = np.unique(edges[edge_ids[shell & (self.element_patch[beside] == index)]])
            tangents = (self._base[1 if along_x else 2][nodes] if index < 0 else
                        self.patches[index].frames(self.drawn[nodes])[0 if along_x else 1])
            groups.append((nodes, tangents))
        return groups
