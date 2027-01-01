"""Energy release rate at the fronts of a crack inside an interface layer (interface_terms.InterfaceLayer, its softening
kind cohesive.CohesiveInterface): CrackFronts finds the ends of the debonded part and reads the jump of the two bodies
there; the layers turn it into G. Host numpy."""
# A crack that runs inside a layer has no singular field: where the traction-free part ends the layer is stretched by a
# finite jump d. The J integral around the front (Rice: along both faces of the layer, over the rest of the bodies) is
#   J = int_0^d t . dd = the work per area the layer at the front has taken up
# - elastic layer: 1/2 k_n <d_n - d_th>^2 + 1/2 k_t |d_t|^2 = half of traction times jump, the energy that the layer
# sets   free per area when the crack runs on. Exact for the model with the layer; for a layer that is stiff against the
#   bodies it is the G of the crack between two bodies joined without a layer.
# - cohesive law: the same integral over the law, stored + dissipated energy per area at the front. Without damage it is
#   the elastic value; it rises to G_c(B) where the layer breaks, so G / G_c = 1 means that the crack has run on from
#   this front (the front named in the table stays that of the initial crack).
# Parts: I opening, II slip across the front (the way the crack runs), III slip along the front (3D). Closed faces give
# no part I: they press on each other (linear solids: they overlap, which is warned).
# Mesh: near the front the stress of the layer changes over the length E' / k or more (thin arms: (E' h^3 / k)^(1/4)).
# Facets there below FINE_SHARE of it give G within about 3 %; longer ones cannot show the peak and give too little (an
# edge crack: -11 % at 0.65 E' / k, -45 % at 3, -90 % at 80).
# 2D: one row per front node and bonded facet beside it. 3D: one per mesh edge between a debonded and a bonded facet, at
# the middle of the edge.
import numpy as np

from ...fem.interface_layers import facet_trace_dofs

PARTS = ('G_I', 'G_II', 'G_III')
FINE_SHARE = 0.25       # facet length at a front / (Young's modulus of the softer body / layer stiffness)


class CrackFronts:
    """Fronts between the debonded and the bonded facets of an attached layer: count f, rows (f,) of their bonded
    facet in the layer, points, normals (side 0 to side 1) and ahead (unit, in the layer, out of the crack) (f, d)."""

    def __init__(self, dofs, layer):
        mesh, debonded = dofs.mesh, layer.debonded
        self.dimension = mesh.points.shape[1]
        nodes = (mesh.faces if self.dimension == 3 else mesh.edges)[layer.facets].astype(np.int64)
        corners = ((0, 1), (0, 2), (1, 2)) if self.dimension == 3 else ((0,), (1,))
        ends = np.stack([nodes[:, list(corner)] for corner in corners], axis=1)   # (k, c, 1 | 2) ascending nodes
        keys = ends[..., 0] * (mesh.n_points if self.dimension == 3 else 0) + ends[..., -1]
        front = np.isin(keys, keys[debonded]) & ~debonded[:, None]
        self.rows, corner = np.nonzero(front)
        if self.dimension == 3:
            from ...fem.assembly3d import _face_basis
            basis = _face_basis(dofs.order, 0.5 * np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]))
        else:
            basis = np.eye(dofs.order + 1)[:2]
        self.basis = basis[corner]
        facets, pairs = layer.facets[self.rows], layer.pairs[self.rows]
        self.local = np.stack([facet_trace_dofs(dofs, facets, pairs[:, side]) for side in (0, 1)], axis=1)
        self.points = mesh.points[ends[self.rows, corner]].mean(axis=1)
        inward = mesh.points[nodes[self.rows]].mean(axis=1) - self.points
        self.normals = self._normals(dofs, layer, facets, pairs[:, 0], corner)
        inward -= np.einsum('fd,fd->f', inward, self.normals)[:, None] * self.normals
        if self.dimension == 3:
            along = np.diff(mesh.points[ends[self.rows, corner]], axis=1)[:, 0]
            inward -= (np.einsum('fd,fd->f', inward, along) / np.einsum('fd,fd->f', along, along))[:, None] * along
        self.ahead = inward / np.linalg.norm(inward, axis=1)[:, None]
        self.sizes = layer.rule.sizes[self.rows]

    def _normals(self, dofs, layer, facets, elements, corner) -> np.ndarray:
        if self.dimension == 3 or not len(facets):
            return layer.rule.normals[self.rows, 0]
        rule = type(layer.rule)(dofs, facets, elements, nodal=True)   # its points start with the two ends
        return rule.normals[np.arange(len(facets)), corner]

    @property
    def count(self) -> int:
        return len(self.rows)

    def jump(self, displacement) -> np.ndarray:
        """(f, d) displacement of side 1 minus side 0."""
        nodal = np.asarray(displacement).reshape(-1, self.dimension)[self.local]
        return np.einsum('fn,fnd->fd', self.basis, nodal[:, 1] - nodal[:, 0])

    def parts(self, jump) -> tuple:
        """(opening (f,), squared slip (f, 1 | 2) across and along the front) of a jump."""
        opening = np.einsum('fd,fd->f', jump, self.normals)
        across = np.einsum('fd,fd->f', jump, self.ahead) ** 2
        if self.dimension == 2:
            return opening, across[:, None]
        slip = jump - opening[:, None] * self.normals
        return opening, np.stack([across, np.maximum(np.einsum('fd,fd->f', slip, slip) - across, 0.0)], axis=1)

    def rows_at(self, time, scale, energies, critical) -> list:
        """Table rows (columns) of the energies (f, parts) at one state; critical (f,) J/m^2 or None."""
        total = energies.sum(axis=1)
        columns = [np.full(self.count, time), np.full(self.count, scale), *self.points.T, *energies.T, total]
        if critical is not None:
            columns.append(total / critical)
        return np.column_stack(columns).tolist()

    def columns(self, critical) -> tuple:
        """(names, units) of the rows."""
        axes, parts = ('x', 'y', 'z')[:self.dimension], PARTS[:self.dimension]
        names = ['time', 'load_factor', *axes, *parts, 'G']
        units = ['s', '1', *('m' for _ in axes), *('J/m^2' for _ in parts), 'J/m^2']
        return (names + ['G_to_critical'], units + ['1']) if critical else (names, units)
