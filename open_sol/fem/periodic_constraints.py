"""Periodic and sector (rotational) symmetry constraints of element meshes: the SymmetryMap of a source boundary onto
its destination (a translation, or a rotation by the sector angle about a centre / axis), dof matching on the two
boundaries (Lagrange dof points; Nedelec-1 edges of tetrahedra / triangles with their orientation), and the
master-slave elimination x = P x_r: PeriodicConstraints ties every dof to +-1 x its class root (x_dst = sign x_src per
pair: periodic +1, antiperiodic -1; a class forced to x = -x is zero), propagates fixed values through the classes,
restricts them to a subset numbering (an assembly's active dofs) and gives the MasterSlaveReduction of a free set
(pattern-stable P^T K P, P^T r, P y, the column of a dof); nedelec_face_ties: the 2 x 2 tie of a face's two degree-2
Nedelec dofs under a map, whose rows with two entries go to `attached` as second terms; nedelec_degree_2_ties: the
degree-2 ties (edge pairs, face ties) of two boundaries from their degree-1 edge pairs; electrode_pairs: +1 ties of
equipotential electrodes (floating conductors); uniform_image_misfit: whether a uniform field is its own image. Host
numpy, scipy inside functions."""
# P has one entry +-1 per row (every free dof stands for its class root), so P^T K P is a scatter of K's entries onto
# the root pairs with the signs s_i s_j: no sparse products, symmetric for symmetric K, explicit zeros kept (the slot
# map is kept per input pattern, so a re-assembly on one pattern gives one reduced pattern: cuDSS plan reuse).
# Rows with a second term (degree-2 Nedelec face dofs, `attached`) add their entries in a short second scatter over the
# matrix entries they touch; without them nothing changes.
import math
from dataclasses import dataclass

import numpy as np

MATCH_TOLERANCE = 1e-7     # x the longest window side [m]: an image this close to a destination point matches it
_SNAP = 1e-15              # rotation matrix entries this close to 0 / +-1 are snapped (exact quarter turns)
FIXED_AGREEMENT = 1e-9     # relative: fixed values tied through a class must agree to this x the largest fixed value
IMAGE_RTOL = 1e-9          # relative misfit above which a uniform field is no image of itself (uniform_image_misfit)
TRANSFORMS = ('translation', 'rotation')


@dataclass(frozen=True)
class SymmetryMap:
    """The map of a source boundary onto its destination: 'translation' by `shift` [m] (2 or 3 entries), or 'rotation'
    by `angle` [rad] counter-clockwise about +axis (3D: axis index 0 / 1 / 2; 2D: about z, axis ignored) through
    `centre` [m] (2 or 3 entries: a point on the axis)."""
    kind: str
    shift: tuple = ()
    angle: float = 0.0
    centre: tuple = ()
    axis: int = 2

    def __post_init__(self):
        if self.kind not in TRANSFORMS:
            raise ValueError(f'SymmetryMap kind must be one of {TRANSFORMS}, got {self.kind!r}')
        if self.kind == 'translation':
            if len(self.shift) not in (2, 3) or not all(math.isfinite(value) for value in self.shift):
                raise ValueError(f'SymmetryMap translation needs a finite 2D / 3D shift, got {self.shift!r}')
            if not any(value != 0.0 for value in self.shift):
                raise ValueError('SymmetryMap translation needs a non-zero shift')
        else:
            if len(self.centre) not in (2, 3) or not all(math.isfinite(value) for value in self.centre):
                raise ValueError(f'SymmetryMap rotation needs a finite 2D / 3D centre, got {self.centre!r}')
            if not (math.isfinite(self.angle) and self.angle != 0.0):
                raise ValueError(f'SymmetryMap rotation needs a finite non-zero angle, got {self.angle!r}')
            if self.axis not in (0, 1, 2):
                raise ValueError(f'SymmetryMap rotation axis must be 0, 1 or 2, got {self.axis!r}')

    @property
    def dimensions(self) -> int:
        return len(self.shift if self.kind == 'translation' else self.centre)

    def matrix(self) -> np.ndarray:
        """(d, d) rotation matrix (identity for a translation); entries within 1e-15 of 0 / +-1 snapped, so quarter and
        half turns map mesh coordinates exactly."""
        dimensions = self.dimensions
        if self.kind == 'translation':
            return np.eye(dimensions)
        cosine, sine = math.cos(self.angle), math.sin(self.angle)
        plane = np.array([[cosine, -sine], [sine, cosine]])
        plane = np.where(np.abs(plane) <= _SNAP, 0.0, plane)
        plane = np.where(np.abs(np.abs(plane) - 1.0) <= _SNAP, np.sign(plane), plane)
        if dimensions == 2:
            return plane
        first, second = [index for index in range(3) if index != self.axis]   # (y, z) about x, (z, x) about y
        if self.axis == 1:
            first, second = 2, 0
        rotation = np.eye(3)
        rotation[np.ix_([first, second], [first, second])] = plane
        return rotation

    def points(self, points) -> np.ndarray:
        """Images (n, d) of points (n, d) [m]."""
        points = np.asarray(points, dtype=np.float64)
        if self.kind == 'translation':
            return points + np.asarray(self.shift, dtype=np.float64)
        centre = np.asarray(self.centre, dtype=np.float64)
        return centre + (points - centre) @ self.matrix().T

    def vectors(self, vectors) -> np.ndarray:
        """Images (n, d) of vectors (n, d): rotated, unchanged by a translation."""
        vectors = np.asarray(vectors, dtype=np.float64)
        return vectors if self.kind == 'translation' else vectors @ self.matrix().T

    def power(self, count) -> 'SymmetryMap':
        """The map applied `count` times (count >= 1)."""
        if count < 1:
            raise ValueError(f'SymmetryMap.power needs count >= 1, got {count}')
        if self.kind == 'translation':
            return SymmetryMap('translation', shift=tuple(count * value for value in self.shift))
        return SymmetryMap('rotation', angle=count * self.angle, centre=self.centre, axis=self.axis)


def uniform_image_misfit(symmetry, sign, vector) -> float:
    """Relative misfit max |sign R v - v| / max |v| of a uniform vector field v (d components) under the map (R its
    rotation; 0 for v = 0): above IMAGE_RTOL a uniform field held beside the tied boundaries is no (anti)periodic image
    of itself (a translation keeps any v with sign +1, a half turn any v with sign -1)."""
    vector = np.asarray(vector, dtype=np.float64).reshape(1, -1)
    size = float(np.abs(vector).max(initial=0.0))
    if size == 0.0:
        return 0.0
    return float(np.abs(float(sign) * symmetry.vectors(vector) - vector).max()) / size


def match_points(source_points, destination_points, symmetry, tolerance, label) -> np.ndarray:
    """Int64 (n_source,) index into destination_points of the image of every source point; ValueError (naming label)
    when an image has no destination point within tolerance [m], two images share one, or a destination point is no
    image: the two boundaries are not meshed as copies of each other under the map."""
    from scipy.spatial import cKDTree
    source = np.asarray(source_points, dtype=np.float64)
    destination = np.asarray(destination_points, dtype=np.float64)
    if not len(source) or not len(destination):
        raise ValueError(f'{label}: the source boundary has {len(source)} and the destination {len(destination)} '
                         'points: both need mesh points (is the face on the window edge?)')
    images = symmetry.points(source)
    distance, nearest = cKDTree(destination).query(images)
    unmatched = np.flatnonzero(distance > tolerance)
    if unmatched.size:
        worst = int(unmatched[np.argmax(distance[unmatched])])
        raise ValueError(f'{label}: {unmatched.size} of {len(source)} source boundary points have no destination '
                         f'point at their image (e.g. {np.round(source[worst], 12).tolist()} -> '
                         f'{np.round(images[worst], 12).tolist()}, {float(distance[worst]):.3g} m from the nearest; '
                         f'tolerance {tolerance:.3g} m): the two boundaries are not meshed as copies of each other '
                         f'under the {symmetry.kind}. Mesh them conforming (periodic mesh sides, a mirrored mesh for a '
                         'half turn about a face midpoint, equal cells for a quarter turn) or fix the map')
    if np.unique(nearest).size != nearest.size:
        raise ValueError(f'{label}: two source boundary points map onto one destination point: the map folds the '
                         'boundary (check the sector angle and centre)')
    if nearest.size != len(destination):
        raise ValueError(f'{label}: {len(destination) - nearest.size} destination boundary points are no image of a '
                         'source point: the destination is meshed finer than the source, or longer (a quarter turn '
                         'needs a square window)')
    return nearest.astype(np.int64)


def lagrange_pairs(points, source_ids, destination_ids, symmetry, tolerance, label) -> tuple:
    """(destination dofs, source dofs) int64 of Lagrange dofs at `points` (n_dofs, d): each source dof with the
    destination dof at its image (match_points)."""
    source_ids = np.asarray(source_ids, dtype=np.int64)
    destination_ids = np.asarray(destination_ids, dtype=np.int64)
    match = match_points(points[source_ids], points[destination_ids], symmetry, tolerance, label)
    return destination_ids[match], source_ids


def nedelec_edge_pairs(mesh, source_edges, destination_edges, symmetry, tolerance, label) -> tuple:
    """(destination edges, source edges, orientation +-1) int64 / float64 of a tetrahedron or triangle mesh's
    Nedelec-1 (Whitney) edge dofs (line integrals from the lower to the higher node): a source edge with the destination
    edge between the images of its nodes; orientation -1 where the image runs from the higher to the lower node. A
    field mapped as E(T x) = s R E(x) has dof_dst = s x orientation x dof_src. ValueError when an image edge is missing
    or off the destination."""
    edges = mesh.edges.astype(np.int64)
    source_edges = np.asarray(source_edges, dtype=np.int64)
    destination_edges = np.asarray(destination_edges, dtype=np.int64)
    source_nodes = np.unique(edges[source_edges])
    destination_nodes = np.unique(edges[destination_edges])
    match = match_points(mesh.points[source_nodes], mesh.points[destination_nodes], symmetry, tolerance, label)
    image_of = np.full(mesh.n_points, -1, dtype=np.int64)
    image_of[source_nodes] = destination_nodes[match]
    ends = image_of[edges[source_edges]]   # images of (lower, higher)
    low, high = np.minimum(ends[:, 0], ends[:, 1]), np.maximum(ends[:, 0], ends[:, 1])
    n_points = np.int64(mesh.n_points)
    keys = edges[:, 0] * n_points + edges[:, 1]   # ascending: TetrahedronMesh edges are unique lexicographic rows
    wanted = low * n_points + high
    found = np.minimum(np.searchsorted(keys, wanted), max(len(keys) - 1, 0))
    missing = keys[found] != wanted
    if missing.any():
        raise ValueError(f'{label}: {int(missing.sum())} source boundary edges have no mesh edge between the images of '
                         'their nodes: the two boundaries are triangulated differently')
    off = ~np.isin(found, destination_edges)
    if off.any():
        raise ValueError(f'{label}: {int(off.sum())} image edges are not on the destination boundary')
    if found.size != destination_edges.size or np.unique(found).size != found.size:
        raise ValueError(f'{label}: the source and destination boundaries have different edge counts '
                         f'({found.size} / {destination_edges.size})')
    orientation = np.where(ends[:, 0] < ends[:, 1], 1.0, -1.0)
    return found.astype(np.int64), source_edges, orientation


def nedelec_face_ties(images) -> tuple:
    """Tie of the two degree-2 Nedelec dofs of a face onto its image face under a rigid map: images (k, 3) the image
    nodes of each face's ascending nodes (a, b, c), the image face's own dofs (fem.elements3d: L_a W_bc, L_b W_ca) named
    by its ascending nodes. Returns int64 / float64 / bool (k, 2) arrays, row slot i of the source face: (slot, sign,
    two, second_slot, second_sign): x_i = sign x'_slot (+ second_sign x'_second_slot where `two`)."""
    # F_i = L_i W_(i+1)(i+2) cyclic over the three nodes, F_0 + F_1 + F_2 = 0. The map carries F_i to e F'_r(i), r(i)
    # the rank of node i's image among the image nodes and e = +-1 the parity of r (an odd r reverses W). With
    # F'_2 = -F'_0 - F'_1 the traces agree when x_i = e ([r(i) = j] - [r(2) = j]) x'_j summed over j = 0, 1.
    rank = np.argsort(np.argsort(np.asarray(images, dtype=np.int64), axis=1), axis=1)
    parity = np.sign((rank[:, 1] - rank[:, 0]) * (rank[:, 2] - rank[:, 0]) * (rank[:, 2] - rank[:, 1]))
    parity = np.broadcast_to(parity[:, None].astype(np.float64), (len(rank), 2))
    own, last = rank[:, :2], np.broadcast_to(rank[:, 2:], (len(rank), 2))
    direct = own < 2
    return np.where(direct, own, last), np.where(direct, parity, -parity), direct & (last < 2), last, -parity


def nedelec_degree_2_ties(mesh, source_faces, destination_faces, edge_pairs, sign, label) -> tuple:
    """Degree-2 Nedelec ties (dofs numbered by fem.dofs3d) of a field mapped as E(T x) = sign R E(x) between two tied
    boundaries, from their degree-1 pairs edge_pairs = (destination edges, source edges, orientation x sign)
    (nedelec_edge_pairs): (edge ties, face ties). Edge ties: (destination, source, +-1) pairs for PeriodicConstraints (a
    reversed image swaps the edge's two dofs, L_lo W and L_hi W, x -1). Face ties: (dofs, image dofs, +-1, second terms)
    for PeriodicConstraints.attached: each SOURCE face's two dofs by those of its image face (nedelec_face_ties; that
    way round no 2 x 2 matrix is inverted); of a boundary mapped onto itself (a half turn) one face of each pair.
    ValueError when a source face has no image face, a face is its own image or a self map does not return after two
    turns."""
    from .mesh3d import _unique_rows
    destination_edges, source_edges, relative = (np.asarray(part) for part in edge_pairs)
    source_faces = np.unique(np.asarray(source_faces, dtype=np.int64))
    destination_faces = np.unique(np.asarray(destination_faces, dtype=np.int64))
    pair = np.array([[0, 1]], dtype=np.int64)
    forward = relative * float(sign) > 0.0
    slots = np.where(forward[:, None], pair, pair[:, ::-1])
    edge_ties = ((2 * destination_edges[:, None] + pair).ravel(), (2 * source_edges[:, None] + slots).ravel(),
                 np.repeat(relative, 2))
    ends = mesh.edges[destination_edges].astype(np.int64)
    image_of = np.full(mesh.n_points, -1, dtype=np.int64)
    image_of[mesh.edges[source_edges]] = np.where(forward[:, None], ends, ends[:, ::-1])
    images = image_of[mesh.faces[source_faces]]   # image nodes of the ascending nodes (every node ends a paired edge)
    rows = np.concatenate([mesh.faces[destination_faces].astype(np.int64), np.sort(images, axis=1)])
    _, row_id = _unique_rows(rows)
    face_at = np.full(len(rows), -1, dtype=np.int64)
    face_at[row_id[:destination_faces.size]] = destination_faces
    image_faces = face_at[row_id[destination_faces.size:]]
    if ((image_faces < 0).any() or np.unique(image_faces).size != image_faces.size
            or image_faces.size != destination_faces.size):
        raise ValueError(f'{label}: the source boundary faces do not map one to one onto the destination faces: the '
                         'two boundaries are triangulated differently')
    if (image_faces == source_faces).any():
        raise ValueError(f'{label}: {int((image_faces == source_faces).sum())} boundary faces are their own image '
                         "(they straddle the rotation axis), which ties a face's degree-2 dofs to each other: mesh a "
                         'line of edges along the axis, or use linear elements')
    position = np.minimum(np.searchsorted(source_faces, image_faces), max(source_faces.size - 1, 0))
    mutual = source_faces[position] == image_faces   # images that are source faces too: a boundary onto itself
    if (image_faces[position[mutual]] != source_faces[mutual]).any():
        raise ValueError(f'{label}: a boundary mapped onto itself must return after two turns (a half turn)')
    keep = ~mutual | (source_faces < image_faces)
    first, base = (2 * (mesh.n_edges + faces[keep])[:, None] for faces in (source_faces, image_faces))
    own, own_sign, two, other, other_sign = nedelec_face_ties(images[keep])
    dofs = first + pair
    return edge_ties, (dofs.ravel(), (base + own).ravel(), float(sign) * own_sign.ravel(),
                       (dofs[two], (base + other)[two], float(sign) * other_sign[two]))


class PeriodicConstraints:
    """Classes of dofs tied by pairs x_dst = sign x_src (union-find with parities, built once per pair set): every tied
    dof = sign_of x its class root; a class whose pairs force x = -x (an antiperiodic dof on a rotation axis, a corner
    of two antiperiodic pairs) is zero. propagate() fixes whole classes from their fixed members, reduction(free) gives
    the master-slave elimination of the remaining free dofs. Dofs attached with a second term (attached) are +-1 x
    their class root + weight x a second free root."""

    def __init__(self, n_dofs, destination, source, sign, label=lambda: 'periodic constraints'):
        self.n_dofs = int(n_dofs)
        self.label = label
        destination = np.asarray(destination, dtype=np.int64).ravel()
        source = np.asarray(source, dtype=np.int64).ravel()
        sign = np.broadcast_to(np.asarray(sign, dtype=np.float64), destination.shape)
        if destination.shape != source.shape:
            raise ValueError(f'{label()}: {destination.size} destination and {source.size} source dofs')
        if destination.size and (min(destination.min(), source.min()) < 0
                                 or max(destination.max(), source.max()) >= self.n_dofs):
            raise ValueError(f'{label()}: a paired dof lies outside 0 .. {self.n_dofs - 1}')
        if not np.all(np.abs(sign) == 1.0):
            raise ValueError(f'{label()}: pair signs must be +1 (periodic) or -1 (antiperiodic)')
        parent, parity, zero = {}, {}, set()

        def find(node):
            path = []
            while parent.get(node, node) != node:
                path.append(node)
                node = parent[node]
            bit = 0
            for member in reversed(path):   # compress: every member points at the root with its total parity
                bit ^= parity[member]
                parity[member] = bit
                parent[member] = node
            return node

        for dst, src, bit in zip(destination.tolist(), source.tolist(), (sign < 0.0).tolist()):
            root_dst, root_src = find(dst), find(src)
            relative = parity.get(dst, 0) ^ int(bit) ^ parity.get(src, 0)
            if root_dst == root_src:
                if relative:
                    zero.add(root_dst)
                continue
            parent[root_dst], parity[root_dst] = root_src, relative
            if root_dst in zero:
                zero.add(root_src)
        tied = np.array(sorted(set(destination.tolist()) | set(source.tolist())), dtype=np.int64)
        roots = np.array([find(node) for node in tied.tolist()], dtype=np.int64)
        signs = np.array([-1.0 if (parity.get(node, 0) if parent.get(node, node) != node else 0) else 1.0
                          for node in tied.tolist()])
        self.tied = tied                                   # int64 dofs of a pair
        self.root_of = roots                               # their class roots
        self.sign_of = signs                               # x_dof = sign_of x_root
        self.zero_of = np.isin(roots, np.fromiter(zero, dtype=np.int64, count=len(zero)))   # class forced to 0
        self._root_full = np.arange(self.n_dofs, dtype=np.int64)
        self._root_full[tied] = roots
        self._sign_full = np.ones(self.n_dofs)
        self._sign_full[tied] = signs
        self._second = None      # (destination, source, weight) second terms of attached dofs, None without
        self._reduction = None   # (free, MasterSlaveReduction) of the last reduction() call

    @property
    def antiperiodic(self) -> bool:
        """True when a class ties a dof to -1 x its root or is zero (the constant is no longer free)."""
        return bool((self.sign_of < 0.0).any() or self.zero_of.any())

    def propagate(self, fixed_value) -> np.ndarray:
        """Copy of fixed_value (float per dof, NaN = free) with every class holding a fixed member (or forced to zero)
        fixed: x = sign_of x root value. ValueError when fixed members of one class disagree (beyond FIXED_AGREEMENT of
        the largest fixed value) or a zero class holds a non-zero value."""
        value = np.array(fixed_value, dtype=np.float64)
        if value.shape != (self.n_dofs,):
            raise ValueError(f'{self.label()}: fixed values need shape ({self.n_dofs},), got {value.shape}')
        tied = self.tied
        if not tied.size:
            return value
        implied = self.sign_of * value[tied]   # the root value each fixed member implies (NaN: free member)
        order = np.argsort(self.root_of, kind='stable')
        roots = self.root_of[order]
        starts = np.flatnonzero(np.r_[True, roots[1:] != roots[:-1]])
        upper = np.fmax.reduceat(implied[order], starts)
        lower = np.fmin.reduceat(implied[order], starts)
        finite = np.abs(value[np.isfinite(value)])
        tolerance = FIXED_AGREEMENT * (float(finite.max()) if finite.size else 0.0)
        disagree = np.isfinite(upper) & (upper - lower > tolerance)
        if disagree.any():
            root = int(roots[starts[np.argmax(disagree)]])
            raise ValueError(f'{self.label()}: dofs tied by the periodic / sector condition are held at different '
                             f'values (class of dof {root}: {float(lower[np.argmax(disagree)]):.6g} vs '
                             f'{float(upper[np.argmax(disagree)]):.6g}): a fixed potential, applied field or face '
                             'condition on one side is not the (anti)periodic image of the other side')
        zero = self.zero_of[order][starts]
        bad_zero = zero & np.isfinite(upper) & (np.maximum(np.abs(upper), np.abs(lower)) > tolerance)
        if bad_zero.any():
            raise ValueError(f'{self.label()}: an antiperiodic class (a dof on the rotation axis or a corner of two '
                             f'antiperiodic pairs) must be 0 but is held at {float(upper[np.argmax(bad_zero)]):.6g}')
        root_value = np.where(zero, 0.0, upper)
        class_value = np.repeat(root_value, np.diff(np.r_[starts, roots.size]))
        held = np.isfinite(class_value)
        members = tied[order][held]
        value[members] = self.sign_of[order][held] * class_value[held]
        if self._second is not None:   # a row held by its class (its first term) needs a second term of 0
            rows, others, _ = self._second
            if (np.isfinite(value[rows]) & (np.abs(value[others]) > tolerance)).any():
                raise ValueError(f'{self.label()}: a dof tied to two others (a degree-2 Nedelec face dof) is held '
                                 'beside a non-zero held value: only zero values can be held there')
        return value

    def restricted(self, ids) -> 'PeriodicConstraints':
        """The classes on a subset numbering (sorted unique int64 `ids` of this numbering: subset dof k = ids[k], e.g.
        the active-element map of an assembly): each class keeps its members in the subset, tied to the lowest of them
        with their relative sign (so a class stays tied through members outside the subset), a zero class stays
        zero."""
        if self._second is not None:
            raise ValueError(f'{self.label()}: constraints with second terms (degree-2 Nedelec face ties) have no '
                             'subset numbering')
        ids = np.asarray(ids, dtype=np.int64)
        if ids.ndim != 1 or (ids.size > 1 and not (np.diff(ids) > 0).all()):
            raise ValueError(f'{self.label()}: restricted needs sorted unique subset ids')
        position = np.minimum(np.searchsorted(ids, self.tied), max(ids.size - 1, 0))
        keep = ids[position] == self.tied if ids.size else np.zeros(self.tied.size, dtype=bool)
        local, roots = position[keep], self.root_of[keep]
        signs, zero = self.sign_of[keep], self.zero_of[keep]
        order = np.lexsort((local, roots))   # by class, lowest subset dof first
        local, roots, signs, zero = local[order], roots[order], signs[order], zero[order]
        first = np.r_[True, roots[1:] != roots[:-1]] if roots.size else np.zeros(0, dtype=bool)
        head = np.maximum.accumulate(np.where(first, np.arange(roots.size), 0)) if roots.size else first.astype(int)
        members = ~first
        zero_heads = local[first & zero]   # a self pair x = -x keeps the class zero
        destination = np.concatenate([local[members], zero_heads])
        source = np.concatenate([local[head[members]], zero_heads])
        sign = np.concatenate([signs[members] * signs[head[members]], -np.ones(zero_heads.size)])
        return PeriodicConstraints(ids.size, destination, source, sign, label=self.label)

    def attached(self, destination, source, sign, second=None) -> 'PeriodicConstraints':
        """New constraints: these classes plus dofs x_dst = sign x_src joined to the class of each src, vectorised (no
        union-find pass: a per-position re-tie, e.g. the rotor-side copies of a sliding interface onto stator edges,
        physics/magnetic/sliding3d). Each destination must be untied here, given once and no source; the new object
        starts without a kept reduction. second: (dst, src, weight) of further terms x_dst += weight x_src, at most one
        per destination (nedelec_face_ties); such a dof and its sources are free together or all held at 0
        (reduction raises otherwise). These constraints may hold second terms already (the face ties of a sector cut
        below the per-position ties of a rotor): kept, but no new tie may end on a dof that has one, nor attach a
        source of one (ValueError: one second term per row holds no longer chain)."""
        destination = np.asarray(destination, dtype=np.int64).ravel()
        source = np.asarray(source, dtype=np.int64).ravel()
        sign = np.broadcast_to(np.asarray(sign, dtype=np.float64), destination.shape)
        if destination.shape != source.shape:
            raise ValueError(f'{self.label()}: {destination.size} destination and {source.size} source dofs')
        if destination.size and (min(destination.min(), source.min()) < 0
                                 or max(destination.max(), source.max()) >= self.n_dofs):
            raise ValueError(f'{self.label()}: an attached dof lies outside 0 .. {self.n_dofs - 1}')
        if not np.all(np.abs(sign) == 1.0):
            raise ValueError(f'{self.label()}: attached signs must be +1 or -1')
        if (np.unique(destination).size != destination.size or np.isin(destination, self.tied).any()
                or np.isin(destination, source).any()):
            raise ValueError(f'{self.label()}: attached destinations must be distinct, untied and no source')
        if second is not None:
            rows, others, weight = (np.asarray(part).ravel() for part in second)
            if not rows.size == others.size == weight.size:
                raise ValueError(f'{self.label()}: second terms need one source and weight per destination')
            if (np.unique(rows).size != rows.size or not np.isin(rows, destination).all()
                    or np.isin(others, destination).any()):
                raise ValueError(f'{self.label()}: second terms need distinct attached destinations and sources that '
                                 'are not attached')
            second = (rows.astype(np.int64), others.astype(np.int64), weight.astype(np.float64)) if rows.size else None
        if self._second is not None:
            rows, others, _ = self._second
            if (np.isin(source, rows).any() or np.isin(destination, others).any()
                    or (second is not None and np.isin(second[1], rows).any())):
                raise ValueError(f'{self.label()}: attached ties chain through a dof that is tied to two others')
            second = self._second if second is None else tuple(
                np.concatenate(parts) for parts in zip(self._second, second))
        root_full, sign_full = self._root_full.copy(), self._sign_full.copy()
        zero_full = np.zeros(self.n_dofs, dtype=bool)
        zero_full[self.tied[self.zero_of]] = True
        root_full[destination] = self._root_full[source]
        sign_full[destination] = sign * self._sign_full[source]
        zero_full[destination] = zero_full[source]
        constraints = PeriodicConstraints.__new__(PeriodicConstraints)
        constraints.n_dofs, constraints.label = self.n_dofs, self.label
        constraints.tied = np.union1d(self.tied, np.concatenate([destination, source]))
        constraints.root_of = root_full[constraints.tied]
        constraints.sign_of = sign_full[constraints.tied]
        constraints.zero_of = zero_full[constraints.tied]
        constraints._root_full, constraints._sign_full = root_full, sign_full
        constraints._second = second
        constraints._reduction = None
        return constraints

    def reduction(self, free) -> 'MasterSlaveReduction':
        """MasterSlaveReduction of the sorted int64 free dofs (those NaN after propagate): column = the class root of
        each, sign its +-1; kept while the free set repeats. ValueError when a free dof's root is not free (a class
        split by the free set: propagate was not applied, or a tied dof is inactive)."""
        free = np.asarray(free, dtype=np.int64)
        kept = self._reduction
        if kept is not None and np.array_equal(kept[0], free):
            return kept[1]
        roots = self._root_full[free]
        masters, column = np.unique(roots, return_inverse=True)
        position = np.minimum(np.searchsorted(free, masters), max(free.size - 1, 0))
        if free.size and not np.array_equal(free[position], masters):
            raise ValueError(f'{self.label()}: a free dof is tied to a dof that is not free (fixed or inactive): '
                             'propagate the fixed values through the periodic classes first')
        zero_free = np.isin(free, self.tied[self.zero_of])
        if zero_free.any():
            raise ValueError(f'{self.label()}: {int(zero_free.sum())} dofs of a zero (antiperiodic) class are free: '
                             'propagate the fixed values first')
        second = None
        if self._second is not None and free.size:
            destination, source, weight = self._second
            roots = self._root_full[source]
            rows = np.minimum(np.searchsorted(free, destination), free.size - 1)
            columns = np.minimum(np.searchsorted(masters, roots), masters.size - 1)
            open_rows = free[rows] == destination
            if (open_rows != (masters[columns] == roots)).any():
                raise ValueError(f'{self.label()}: a dof tied to two others (a degree-2 Nedelec face dof) is free but '
                                 'one of those is not (fixed or inactive), or the reverse')
            if open_rows.any():   # (rows held whole, at 0: faces of elements outside the solve)
                second = (rows[open_rows], columns[open_rows], (weight * self._sign_full[source])[open_rows])
        reduction = MasterSlaveReduction(free, column.astype(np.int64), self._sign_full[free], position, self.label,
                                         second)
        self._reduction = (free.copy(), reduction)
        return reduction


class MasterSlaveReduction:
    """x_free = P y on a free set: each free dof = sign x its column (class root) y[column]; master[c] the position in
    the free set of column c's root. reduce(K_ff) = P^T K_ff P (pattern kept per input pattern), restrict(r) = P^T r,
    prolong(y) = P y, masters(x) = the root values of a free vector. second: (rows, columns, weights) of a second entry
    in some rows of P (at most one per row; PeriodicConstraints.attached), None: one entry per row."""

    def __init__(self, free, column, sign, master, label, second=None):
        self.free = free
        self.column = column
        self.sign = np.asarray(sign, dtype=np.float64)
        self.master = np.asarray(master, dtype=np.int64)
        self.label = label
        self.n_free = int(free.size)
        self.n_reduced = int(self.master.size)
        self.second = second
        # (indptr, indices of the input, slot per entry, weights, reduced indptr / indices, the second terms' (slot,
        # input entry, weight) or None)
        self._pattern = None

    @property
    def prolongation(self):
        """Host CSR P (n_free, n_reduced) of +-1 entries (and the second terms' weights)."""
        import scipy.sparse
        values, rows, columns = self.sign, np.arange(self.n_free), self.column
        if self.second is not None:
            values = np.concatenate([values, self.second[2]])
            rows, columns = np.concatenate([rows, self.second[0]]), np.concatenate([columns, self.second[1]])
        return scipy.sparse.csr_matrix((values, (rows, columns)), shape=(self.n_free, self.n_reduced))

    def _second_entries(self, rows, columns) -> tuple:
        """(keys, input entries, weights) of the P^T K P contributions with a second term on the row, on the column and
        on both sides, for the input entries (rows, columns); key = reduced row x n_reduced + reduced column."""
        second_rows, second_columns, second_weights = self.second
        term = np.full(self.n_free, -1, dtype=np.int64)
        term[second_rows] = np.arange(second_rows.size)
        left, right = term[rows], term[columns]
        on_row, on_column = np.flatnonzero(left >= 0), np.flatnonzero(right >= 0)
        both = on_row[right[on_row] >= 0]
        n_reduced = np.int64(self.n_reduced)
        keys = np.concatenate([second_columns[left[on_row]] * n_reduced + self.column[columns[on_row]],
                               self.column[rows[on_column]] * n_reduced + second_columns[right[on_column]],
                               second_columns[left[both]] * n_reduced + second_columns[right[both]]])
        weights = np.concatenate([second_weights[left[on_row]] * self.sign[columns[on_row]],
                                  self.sign[rows[on_column]] * second_weights[right[on_column]],
                                  second_weights[left[both]] * second_weights[right[both]]])
        return keys, np.concatenate([on_row, on_column, both]), weights

    def reduce(self, matrix):
        """Canonical CSR P^T K P (n_reduced square) of a host CSR K on the free set (real or complex): entries
        scattered onto the column pairs with s_i s_j; explicit zeros kept, the slot map kept while K's index arrays
        repeat."""
        from scipy.sparse import csr_matrix
        matrix = matrix.tocsr()
        if matrix.shape != (self.n_free, self.n_free):
            raise ValueError(f'{self.label()}: reduce needs a ({self.n_free}, {self.n_free}) matrix, got {matrix.shape}')
        kept = self._pattern
        if kept is None or not (_same_array(kept[0], matrix.indptr) and _same_array(kept[1], matrix.indices)):
            rows = np.repeat(np.arange(self.n_free, dtype=np.int64), np.diff(matrix.indptr))
            columns = matrix.indices.astype(np.int64)
            n_reduced = np.int64(self.n_reduced)
            keys = self.column[rows] * n_reduced + self.column[columns]
            if self.second is not None:
                further_keys, entries, further_weights = self._second_entries(rows, columns)
                keys = np.concatenate([keys, further_keys])
            unique, slot = np.unique(keys, return_inverse=True)
            slot = slot.ravel()
            indptr = np.zeros(self.n_reduced + 1, dtype=np.int64)
            np.cumsum(np.bincount(unique // n_reduced, minlength=self.n_reduced), out=indptr[1:])
            further = None if self.second is None else (slot[rows.size:], entries, further_weights)
            kept = self._pattern = (matrix.indptr, matrix.indices, slot[:rows.size],
                                    self.sign[rows] * self.sign[columns], indptr, (unique % n_reduced).astype(np.int64),
                                    further)
        _, _, slot, weights, indptr, indices, further = kept
        count = indices.size

        def gathered(part):
            values = np.bincount(slot, weights * part, minlength=count)
            if further is not None:
                values += np.bincount(further[0], further[2] * part[further[1]], minlength=count)
            return values

        data = matrix.data
        values = gathered(data.real) + 1j * gathered(data.imag) if np.iscomplexobj(data) else gathered(data)
        return csr_matrix((values, indices.copy(), indptr.copy()), shape=(self.n_reduced, self.n_reduced))

    def reduce_rows(self, matrix):
        """P^T C of a host sparse C with n_free rows (a coupling block or border rows): CSR (n_reduced, columns)."""
        return (self.prolongation.T @ matrix.tocsr()).tocsr()

    def restrict(self, vector) -> np.ndarray:
        """P^T r of a free-set vector (real or complex)."""
        vector = np.asarray(vector)
        weighted = self.sign * vector
        if np.iscomplexobj(weighted):
            result = (np.bincount(self.column, weighted.real, minlength=self.n_reduced)
                      + 1j * np.bincount(self.column, weighted.imag, minlength=self.n_reduced))
        else:
            result = np.bincount(self.column, weighted, minlength=self.n_reduced)
        if self.second is not None:
            rows, columns, weights = self.second
            np.add.at(result, columns, weights * vector[rows])
        return result

    def restrict_absolute(self, vector) -> np.ndarray:
        """|P|^T |r|: per column the sum of its members' magnitudes (a bound of |P^T r|)."""
        magnitude = np.abs(vector)
        result = np.bincount(self.column, magnitude, minlength=self.n_reduced)
        if self.second is not None:
            rows, columns, weights = self.second
            np.add.at(result, columns, np.abs(weights) * magnitude[rows])
        return result

    def any_rows(self, mask) -> np.ndarray:
        """Bool (n_reduced,): a column with a True member of a free-set mask (anchored rows of the reduced system)."""
        return self.restrict_absolute(np.asarray(mask, dtype=np.float64)) > 0.0

    def prolong(self, reduced) -> np.ndarray:
        """P y: the free-set vector of reduced values (real or complex)."""
        reduced = np.asarray(reduced)
        values = self.sign * reduced[self.column]
        if self.second is not None:
            rows, columns, weights = self.second
            values[rows] += weights * reduced[columns]   # (one second term per row)
        return values

    def masters(self, vector) -> np.ndarray:
        """The reduced vector of a free-set vector's root values (a start value of an iterative solve)."""
        return np.asarray(vector)[self.master]

    def column_of(self, dofs) -> np.ndarray:
        """Int64 reduced column (the class root's unknown) of dofs of the reduced numbering (members of `free`, e.g.
        an electrode's root: its charge / current load and its potential sit there); ValueError for a dof that is not
        free (fixed, inactive or out of range)."""
        dofs = np.asarray(dofs, dtype=np.int64)
        if not dofs.size:
            return np.zeros(dofs.shape, dtype=np.int64)
        missing = dofs.size
        if self.n_free:
            position = np.minimum(np.searchsorted(self.free, dofs), self.n_free - 1)
            missing = int(np.sum(self.free[position] != dofs))
        if missing:
            raise ValueError(f'{self.label()}: column_of needs free dofs; {missing} of the {dofs.size} given dofs are '
                             'fixed, inactive or out of range')
        if self.second is not None and np.isin(position, self.second[0]).any():
            raise ValueError(f'{self.label()}: column_of a dof tied to two others (it has no single column)')
        return self.column[position]


def electrode_pairs(electrode_dof_sets, names=None, label=lambda: 'electrodes') -> tuple:
    """(destination, source, sign) int64 / int64 / float64 pairs of equipotential electrodes for PeriodicConstraints /
    add_periodic_pairs: every dof of an electrode (an int dof array) tied with +1 to its lowest dof (the electrode's
    root). ValueError when an electrode has no dof or a dof belongs to two electrodes (a shared node would short them
    silently: separate them or merge the selections); names (one per electrode) for the messages."""
    sets = [np.unique(np.asarray(ids, dtype=np.int64)) for ids in electrode_dof_sets]
    names = [f'electrode {index}' for index in range(len(sets))] if names is None else [str(name) for name in names]
    if len(names) != len(sets):
        raise ValueError(f'{label()}: {len(names)} names for {len(sets)} electrodes')
    for name, ids in zip(names, sets):
        if not ids.size:
            raise ValueError(f"{label()}: '{name}' selects no dof (no mesh boundary or active element under it)")
    if not sets:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty.copy(), np.zeros(0)
    every = np.concatenate(sets)
    owner = np.repeat(np.arange(len(sets)), [ids.size for ids in sets])
    order = np.argsort(every, kind='stable')
    shared = np.flatnonzero(every[order][1:] == every[order][:-1])
    if shared.size:
        first, second = int(owner[order][shared[0]]), int(owner[order][shared[0] + 1])
        raise ValueError(f"{label()}: '{names[first]}' and '{names[second]}' share {shared.size} mesh dof(s) "
                         '(touching electrodes are one conductor): separate them or merge the selections')
    destination = np.concatenate([ids[1:] for ids in sets])
    source = np.concatenate([np.full(ids.size - 1, ids[0]) for ids in sets])
    return destination, source.astype(np.int64), np.ones(destination.size)


def _same_array(kept, current) -> bool:
    return kept is current or (kept.shape == current.shape and np.array_equal(kept, current))
