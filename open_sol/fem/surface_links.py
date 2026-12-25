"""Conductance between facing surfaces that share no mesh node (bodies in contact across a void clearance): SurfaceLink,
the term int h (u_s - u_m) (v_s - v_m) dA of a scalar unknown on tetrahedra, given at integration points that pair a
point of a slave face with its partner on a master face, with a conductance per point. FEMDiffusionSystem3D.set_link
adds it to the operator. Host numpy, vectorised over the points."""
# Discrete form: at point g the jump [u] = a_g . u with a_g = [N_s, -N_m], the unknown's own P1 / P2 traces of the two
# faces; matrix = sum_g w_g h_g a_g a_g^T. Every row sums to 0 (both bases sum to 1, also at a master coordinate
# slightly off the face), so what leaves one side enters the other to round-off, whatever the points, weights and
# meshes; with h >= 0 the term is symmetric positive semidefinite. Facing surfaces welded at their nodes need no
# pairing: fem.interface_layers.
# Pattern: one dense block per distinct (slave face, master face) pair, explicit zeros kept (open points: h = 0), so
# only another pairing changes the pattern of the summed operator (diffusion.SlotSum / ReducedSplit keep their maps).
import numpy as np

from .assembly import _to_csr, append_blocks

_CHUNK_POINTS = 20_000   # points whose products a a^T are held at once (P2: 12 x 12 doubles each, 23 MB)


def _trace_values(order, bary) -> np.ndarray:
    """(n, 3 | 6) P1 / P2 values at barycentric coordinates (n, 3) of a face, in the order of
    DofMap3D.face_local_dofs: nodes a, b, c, then the edges ab, ac, bc."""
    if order == 1:
        return bary
    a, b, c = bary.T
    return np.stack([a * (2.0 * a - 1.0), b * (2.0 * b - 1.0), c * (2.0 * c - 1.0), 4.0 * a * b, 4.0 * a * c,
                     4.0 * b * c], axis=1)


class SurfaceLink:
    """Points joining two sides on a Lagrange map `full` (DofMap3D, order 1 or 2). slave, master: (mesh faces (n,), the
    element of the body behind each (n,), corner nodes (n, 3) in any order, barycentric coordinates (n, 3) for those
    nodes), points of one face pair in one run; weight (n,) [m^2], conductance (n,) >= 0 [c / m]. scale: factor of the
    reported totals (images under mirror planes). Immutable: a new state is a new object."""

    def __init__(self, full, slave, master, weight, conductance, scale=1.0):
        conductance = np.asarray(conductance, dtype=np.float64)
        if not (np.isfinite(conductance).all() and (conductance >= 0.0).all()):
            raise ValueError('a surface conductance must be finite and >= 0')
        self.scale = float(scale)
        self.weighted = np.asarray(weight, dtype=np.float64) * conductance   # w h per point
        n_points = self.weighted.size
        slave_faces, master_faces = (np.asarray(side[0], dtype=np.int64) for side in (slave, master))
        starts = np.ones(n_points, dtype=bool)
        starts[1:] = (slave_faces[1:] != slave_faces[:-1]) | (master_faces[1:] != master_faces[:-1])
        self.first = np.flatnonzero(starts)              # first point of each face pair
        self.pair = np.cumsum(starts) - 1                # face pair of each point
        self.faces = np.unique(np.concatenate([slave_faces, master_faces]))
        self.elements = np.stack([np.asarray(side[1], dtype=np.int64) for side in (slave, master)], axis=1)   # (n, 2)
        bases, dofs = [], []
        for faces, elements, nodes, coordinates in (slave, master):
            nodes = np.asarray(nodes, dtype=np.int64).reshape(-1, 3)
            order = np.argsort(nodes, axis=1)
            if not np.array_equal(np.take_along_axis(nodes, order, axis=1), full.mesh.faces[faces]):
                raise ValueError('the corner nodes of a surface link are not those of its mesh faces')
            coordinates = np.asarray(coordinates, dtype=np.float64).reshape(-1, 3)
            bases.append(_trace_values(full.order, np.take_along_axis(coordinates, order, axis=1)))
            dofs.append(full.face_local_dofs(np.asarray(faces)[self.first],
                                             elements=np.asarray(elements)[self.first]))
        self.jump_basis = np.concatenate([bases[0], -bases[1]], axis=1)   # a_g (n, 6 | 12)
        self.dofs = np.concatenate(dofs, axis=1)                          # (n pairs, 6 | 12)

    def same_as(self, other) -> bool:
        """True when both add the same term to the operator."""
        return (self.scale == other.scale
                and all(np.array_equal(getattr(self, name), getattr(other, name))
                        for name in ('weighted', 'first', 'dofs', 'elements', 'jump_basis')))

    def matrix(self, n_dofs):
        """CSR (n_dofs, n_dofs) of the term (header "Discrete form")."""
        rows, cols, values = [], [], []
        stops = np.append(self.first, self.weighted.size)
        bounds = np.unique(np.append(np.searchsorted(self.first, np.arange(0, self.weighted.size, _CHUNK_POINTS)),
                                     self.first.size))
        for start, stop in zip(bounds[:-1], bounds[1:]):
            points = slice(stops[start], stops[stop])
            scaled = np.sqrt(self.weighted[points])[:, None] * self.jump_basis[points]
            blocks = np.add.reduceat(scaled[:, :, None] * scaled[:, None, :], self.first[start:stop] - stops[start],
                                     axis=0)
            append_blocks(rows, cols, values, self.dofs[start:stop], blocks)
        return _to_csr(rows, cols, values, (n_dofs, n_dofs))

    def jump(self, values) -> np.ndarray:
        """(n,) u_slave - u_master at the points for dof values (n_dofs,)."""
        return np.einsum('nr,nr->n', self.jump_basis, np.asarray(values, dtype=np.float64)[self.dofs[self.pair]])

    def totals(self, values) -> tuple:
        """(flow from the slave to the master side sum w h [u], loss sum w h [u]^2, conductance sum w h), x scale."""
        jump = self.jump(values)
        flow = self.weighted * jump
        return self.scale * float(flow.sum()), self.scale * float(flow @ jump), self.scale * float(self.weighted.sum())

    def element_loss(self, values, n_elements) -> np.ndarray:
        """(n_elements,) loss w h [u]^2 of the points (unscaled), half in the element behind each side."""
        half = 0.5 * self.weighted * self.jump(values) ** 2
        return (np.bincount(self.elements[:, 0], weights=half, minlength=n_elements)
                + np.bincount(self.elements[:, 1], weights=half, minlength=n_elements))
