"""Periodic and sector (rotational) symmetry constraints of element meshes: the SymmetryMap of a source boundary onto
its destination (a translation, or a rotation by the sector angle about a centre / axis), dof matching on the two
boundaries (Lagrange dof points; tetrahedral Nedelec-1 edges with their orientation), and the master-slave elimination
x = P x_r: PeriodicConstraints ties every dof to +-1 x its class root (x_dst = sign x_src per pair: periodic +1,
antiperiodic -1; a class forced to x = -x is zero), propagates fixed values through the classes and gives the
MasterSlaveReduction of a free set (pattern-stable P^T K P, P^T r, P y). Host numpy, scipy inside functions."""
# P has one entry +-1 per row (every free dof stands for its class root), so P^T K P is a scatter of K's entries onto
# the root pairs with the signs s_i s_j: no sparse products, symmetric for symmetric K, explicit zeros kept (the slot
# map is kept per input pattern, so a re-assembly on one pattern gives one reduced pattern: cuDSS plan reuse).
import math
from dataclasses import dataclass

import numpy as np

MATCH_TOLERANCE = 1e-7     # x the longest window side [m]: an image this close to a destination point matches it
_SNAP = 1e-15              # rotation matrix entries this close to 0 / +-1 are snapped (exact quarter turns)
FIXED_AGREEMENT = 1e-9     # relative: fixed values tied through a class must agree to this x the largest fixed value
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
    """(destination edges, source edges, orientation +-1) int64 / float64 of a tetrahedron mesh's Nedelec-1 edge dofs
    (line integrals from the lower to the higher node): a source edge with the destination edge between the images of
    its nodes; orientation -1 where the image runs from the higher to the lower node. A field mapped as E(T x) = s R
    E(x) has dof_dst = s x orientation x dof_src. ValueError when an image edge is missing or off the destination."""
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


class PeriodicConstraints:
    """Classes of dofs tied by pairs x_dst = sign x_src (union-find with parities, built once per pair set): every tied
    dof = sign_of x its class root; a class whose pairs force x = -x (an antiperiodic dof on a rotation axis, a corner
    of two antiperiodic pairs) is zero. propagate() fixes whole classes from their fixed members, reduction(free) gives
    the master-slave elimination of the remaining free dofs."""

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
        return value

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
        reduction = MasterSlaveReduction(free, column.astype(np.int64), self._sign_full[free], position, self.label)
        self._reduction = (free.copy(), reduction)
        return reduction


class MasterSlaveReduction:
    """x_free = P y on a free set: each free dof = sign x its column (class root) y[column]; master[c] the position in
    the free set of column c's root. reduce(K_ff) = P^T K_ff P (pattern kept per input pattern), restrict(r) = P^T r,
    prolong(y) = P y, masters(x) = the root values of a free vector."""

    def __init__(self, free, column, sign, master, label):
        self.free = free
        self.column = column
        self.sign = np.asarray(sign, dtype=np.float64)
        self.master = np.asarray(master, dtype=np.int64)
        self.label = label
        self.n_free = int(free.size)
        self.n_reduced = int(self.master.size)
        self._pattern = None   # (indptr, indices of the input, slot per entry, weights, reduced indptr / indices)

    @property
    def prolongation(self):
        """Host CSR P (n_free, n_reduced) of +-1 entries."""
        import scipy.sparse
        return scipy.sparse.csr_matrix((self.sign, (np.arange(self.n_free), self.column)),
                                       shape=(self.n_free, self.n_reduced))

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
            unique, slot = np.unique(keys, return_inverse=True)
            indptr = np.zeros(self.n_reduced + 1, dtype=np.int64)
            np.cumsum(np.bincount(unique // n_reduced, minlength=self.n_reduced), out=indptr[1:])
            kept = self._pattern = (matrix.indptr, matrix.indices, slot.ravel(),
                                    self.sign[rows] * self.sign[columns], indptr, (unique % n_reduced).astype(np.int64))
        _, _, slot, weights, indptr, indices = kept
        count = indices.size
        data = matrix.data
        if np.iscomplexobj(data):
            values = (np.bincount(slot, weights * data.real, minlength=count)
                      + 1j * np.bincount(slot, weights * data.imag, minlength=count))
        else:
            values = np.bincount(slot, weights * data, minlength=count)
        return csr_matrix((values, indices.copy(), indptr.copy()), shape=(self.n_reduced, self.n_reduced))

    def reduce_rows(self, matrix):
        """P^T C of a host sparse C with n_free rows (a coupling block or border rows): CSR (n_reduced, columns)."""
        return (self.prolongation.T @ matrix.tocsr()).tocsr()

    def restrict(self, vector) -> np.ndarray:
        """P^T r of a free-set vector (real or complex)."""
        vector = np.asarray(vector)
        weighted = self.sign * vector
        if np.iscomplexobj(weighted):
            return (np.bincount(self.column, weighted.real, minlength=self.n_reduced)
                    + 1j * np.bincount(self.column, weighted.imag, minlength=self.n_reduced))
        return np.bincount(self.column, weighted, minlength=self.n_reduced)

    def any_rows(self, mask) -> np.ndarray:
        """Bool (n_reduced,): a column with a True member of a free-set mask (anchored rows of the reduced system)."""
        return np.bincount(self.column, np.asarray(mask, dtype=np.float64), minlength=self.n_reduced) > 0.0

    def prolong(self, reduced) -> np.ndarray:
        """P y: the free-set vector of reduced values (real or complex)."""
        return self.sign * np.asarray(reduced)[self.column]

    def masters(self, vector) -> np.ndarray:
        """The reduced vector of a free-set vector's root values (a start value of an iterative solve)."""
        return np.asarray(vector)[self.master]


def _same_array(kept, current) -> bool:
    return kept is current or (kept.shape == current.shape and np.array_equal(kept, current))
