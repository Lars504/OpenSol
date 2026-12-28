"""SolidFace: a planar film (seen from above) on the flat upper face of a solid drawn as an axisymmetric section (r, z):
what the vibrations of azimuthal order m of that solid are in the plane of the film. Host numpy, scipy inside
functions."""
# The solid's mode is u_r = U_r cos(m phi), u_z = U_z cos(m phi), u_phi = U_phi sin(m phi) (wall_motion.py), z up, phi
# counter-clockwise from the x axis of the film's drawing. In the plane it is one of two equal standing vibrations, the
# other turned by a quarter wave (m >= 1; m = 0 has one): partner q has m phi - q pi / 2 in place of m phi. A flow
# mixes them, so both are unknowns of the film. SolidModes of order m have the mass of the travelling wave, twice that
# of a standing one: here U is sqrt(2) times as large, for a modal mass of 1 again.
# The film has only the waves that its own mesh carries, all orders at once; the solid moves in those of order m alone.
from dataclasses import dataclass

import numpy as np

from .driven_wall import DrivenSolid
from .wall_motion import SolidModes

ROUND = 1e-3                   # part of its radius by which the outline of a film may leave a circle, to have a middle
_SLACK = 1e-6                  # part of the radius by which the film may stand over the rim (rounding of the drawing)


class SolidFace:
    """The face of a solid (its mesh, bool per element) under a planar film space; order: the m of the solid; height
    [m]: z of the face (None: the only one under the whole film); axis (x, y) [m] of the solid in the film's drawing
    (None: the middle of a round film)."""

    def __init__(self, space, mesh, elements, order, name, height=None, axis=None):
        self.space, self.name, self.order = space, name, int(order)
        self.partners = 2 if self.order else 1
        self.axis = self._middle() if axis is None else np.asarray(axis, dtype=np.float64)
        across = space.dof_points[:, :2] - self.axis
        self.radii, self.angles = np.hypot(*across.T), np.arctan2(across[:, 1], across[:, 0])
        self.film_radius = float(self.radii.max())
        self.mesh, self.elements = mesh, np.asarray(elements, dtype=bool)
        self.height, self.edges, self.radius = self._face(mesh, self.elements, height)
        first, second = mesh.edge_elements[self.edges].T
        self._under = np.where(self.elements[first], first, second)                     # element below each edge

    def _middle(self) -> np.ndarray:
        """The centre of a film with a round outer edge."""
        points = self.space.dof_points[:, :2]
        low, high = points.min(axis=0), points.max(axis=0)
        middle, half = 0.5 * (low + high), 0.5 * (high - low)
        farthest = float(np.hypot(*(points - middle).T).max())
        if np.abs(farthest / half - 1.0).max() > ROUND:
            raise ValueError(f"superfluid film: where the axis of the solid '{self.name}' passes through this film is "
                             'not clear, its outer edge is no circle: give axis_x and axis_y in the coupling')
        return middle

    def _face(self, mesh, elements, height) -> tuple:
        """(z, edges of the mesh ordered by r, outer radius) of the face."""
        from ...fem.mesh import one_sided
        inner = min(float(self.radii.min()), float(np.hypot(*(self.space.points[..., :2] - self.axis).T).min()))
        size = float(np.ptp(mesh.points[np.unique(mesh.triangles[elements]), 1]))
        edges = np.flatnonzero(one_sided(mesh.edge_elements, elements) & (mesh.edge_curve < 0))
        ends = mesh.points[mesh.edges[edges]]                                                       # (n, 2, 2)
        flat = np.abs(ends[:, 0, 1] - ends[:, 1, 1]) <= 1e-9 * size
        edges, ends = edges[flat], ends[flat]
        first, second = mesh.edge_elements[edges].T
        own = np.where(elements[first], first, second)
        up = mesh.centroids()[own, 1] < ends[:, 0, 1]
        levels = ends[up, 0, 1]
        climb = np.argsort(levels)
        edges, levels = edges[up][climb], levels[climb]
        found, widest = [], 0.0
        for chosen in np.split(edges, np.flatnonzero(np.diff(levels) > 1e-6 * size) + 1):
            radii = np.sort(mesh.points[mesh.edges[chosen], 0], axis=1)
            order = np.argsort(radii[:, 0])
            chosen, radii = chosen[order], radii[order]
            gaps = np.flatnonzero(radii[1:, 0] - radii[:-1, 1] > _SLACK * radii.max(initial=0.0)) + 1
            for part in np.split(np.arange(len(chosen)), gaps) if len(chosen) else ():
                low, high = float(radii[part[0], 0]), float(radii[part[-1], 1])
                widest = max(widest, high)
                if low <= inner + _SLACK * high and self.film_radius <= high * (1.0 + _SLACK):
                    found.append((float(mesh.points[mesh.edges[chosen[part[0]], 0], 1]), chosen[part], high))
        if height is not None:
            found = [face for face in found if abs(face[0] - height) <= 1e-3 * size]
        if len(found) == 1:
            return found[0]
        film = (f'the film, drawn from r = {inner:.4g} to {self.film_radius:.4g} m around the axis at x = '
                f'{self.axis[0]:.4g} m, y = {self.axis[1]:.4g} m')
        if found:
            raise ValueError(f"superfluid film: '{self.name}' has several faces under {film}: at z = "
                             f"{', '.join(f'{face[0]:.6g}' for face in found)} m. "
                             'Give one as face_height in the coupling')
        raise ValueError(f"superfluid film: '{self.name}' has no flat upper face" + (
            '' if height is None else f' at z = {height:.6g} m') + f' under all of {film}; its widest face ends at r = '
            f'{widest:.4g} m. Draw both with one radius, and check axis_x, axis_y and face_height of the coupling')

    def _at(self, radii) -> tuple:
        """(number of the edge, 0..1 along it, away from the axis) of radii (n,)."""
        ends = np.sort(self.mesh.points[self.mesh.edges[self.edges], 0], axis=1)
        at = np.clip(np.searchsorted(ends[:, 0], radii, side='right') - 1, 0, len(ends) - 1)
        return at, np.clip((radii - ends[at, 0]) / (ends[at, 1] - ends[at, 0]), 0.0, 1.0)

    def below(self, values) -> np.ndarray:
        """Per film element the value (one per mesh element) of the solid under its middle."""
        middles = self.space.points[..., :2].mean(axis=1) - self.axis
        return values[self._under[self._at(np.hypot(*middles.T))[0]]]

    def matrices(self, entities, order) -> list:
        """Per partner the sparse (3 n_dofs, 3 n) matrix from (U_r, U_z, U_phi) at the solid's mesh entities (n,), an
        element order, to (u_x, u_y, u_z) at the film's dofs."""
        import scipy.sparse
        mesh = self.mesh
        nodes = mesh.edges[self.edges]
        near, far = np.take_along_axis(nodes, np.argsort(mesh.points[nodes, 0], axis=1), axis=1).T
        at, t = self._at(self.radii)
        parts = ([(near, 1.0 - t), (far, t)] if order == 1 else
                 [(near, (1.0 - t) * (1.0 - 2.0 * t)), (far, t * (2.0 * t - 1.0)),
                  (mesh.n_points + self.edges, 4.0 * t * (1.0 - t))])
        turned = np.where(self.radii > 1e-9 * self.radius, self.angles, 0.0)           # on the axis any angle serves
        cosine, sine, result = np.cos(turned), np.sin(turned), []
        for partner in range(self.partners):
            phase = self.order * turned - 0.5 * np.pi * partner
            even, odd = np.cos(phase), np.sin(phase)
            entries = [(0, 0, cosine * even), (0, 2, -sine * odd), (1, 0, sine * even), (1, 2, cosine * odd),
                       (2, 1, even)]
            rows, columns, values = [], [], []
            for wanted, weight in parts:
                places = np.searchsorted(entities, wanted)
                if (entities[np.minimum(places, len(entities) - 1)] != wanted).any():
                    raise RuntimeError(f"superfluid film: the face of '{self.name}' is no part of its solution")
                for row, column, factor in entries:
                    rows.append(3 * np.arange(len(at)) + row)
                    columns.append(3 * places[at] + column)
                    values.append(weight * factor)
            result.append(scipy.sparse.csr_matrix(
                (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
                shape=(3 * len(at), 3 * len(entities))))
        return result

    def shapes_around(self, solid, entities, azimuths) -> np.ndarray:
        """(modes of FaceModes, azimuths, n, 3) displacement of mesh entities (n,) of the solid, turned to the azimuths
        [rad]."""
        profiles = self.partners ** 0.5 * solid.at_entities(self.mesh, entities)[0]                          # (n, 3, k)
        radial, up, around = np.moveaxis(profiles, 1, 0)[..., None]                                          # (n, k, 1)
        cosine, sine, parts = np.cos(azimuths), np.sin(azimuths), []
        for partner in range(self.partners):
            phase = self.order * azimuths - 0.5 * np.pi * partner
            even, odd = np.cos(phase), np.sin(phase)
            parts.append(np.stack([radial * even * cosine - around * odd * sine,
                                   radial * even * sine + around * odd * cosine, up * even], axis=-1))
        return np.moveaxis(np.concatenate(parts, axis=1), 0, 2)

    def modes(self, solid) -> 'FaceModes':
        """The modes of the solid (wall_motion.SolidModes) as motions of the plane, all of one partner first."""
        count, scale = len(solid.numbers), self.partners ** 0.5
        profiles = scale * solid.shapes.reshape(-1, count)
        shapes = [(matrix @ profiles).reshape(-1, 3, count) for matrix in self.matrices(solid.entities, solid.order)]

        def both(values):
            return np.tile(values, self.partners)
        return FaceModes(solid.label, both(solid.numbers), both(solid.squares), scale * both(solid.largest),
                         np.kron(np.eye(self.partners), solid.overlap), np.asarray(self.space.dof_entities),
                         np.concatenate(shapes, axis=-1), self.space.order, body=solid)

    def text(self) -> str:
        """Where the film lies."""
        covered = '' if self.film_radius > (1.0 - ROUND) * self.radius else f' of {self.radius:.4g}'
        return (f"the film lies on the upper face of '{self.name}' at z = {self.height:.4g} m, out to r = "
                f'{self.film_radius:.4g}{covered} m; its axis is at x = {self.axis[0]:.4g} m, y = {self.axis[1]:.4g} m '
                'in the view from above')

    def notes(self, squares, ends_at_edge) -> list:
        """What the results leave out; squares: W^2 of the solid's modes; ends_at_edge: no helium beyond the film."""
        lost = float(np.max(squares.imag / squares.real))
        return [("left out: helium anywhere else on " if ends_at_edge else
                 "left out: helium on the rim and underside, and the flow there, of ") + f"'{self.name}'; "
                + (f'loss factor of its vibration {lost:.3g}' if lost else
                   'its vibration has no loss (mechanical_loss_factor)')]


@dataclass(frozen=True, eq=False)
class FaceModes(SolidModes):
    """SolidModes in the plane (shapes at the dofs of the film); body: those of the section they come from."""
    body: SolidModes = None

    def largest_displacement(self, amplitudes) -> float:
        parts = np.reshape(amplitudes, (-1, len(self.body.numbers)))
        first, second = (len(parts) ** 0.5 * (self.body.shapes @ part) for part in (parts[0], parts[-1]))  # (n, 3)
        if len(parts) == 1:
            return float(np.linalg.norm(first, axis=1).max())
        # |a cos + b sin|^2 of u_r and u_z, |a sin - b cos|^2 of u_phi, largest over m phi
        size, other = np.abs(first) ** 2, np.abs(second) ** 2
        sense = np.array([1.0, 1.0, -1.0])
        swing = np.hypot(0.5 * (size - other) @ sense, (first * second.conj()).real @ sense)
        return float(np.sqrt((0.5 * (size + other).sum(axis=1) + swing).max()))


class FaceSolid(DrivenSolid):
    """The DrivenSolid of a SolidFace: motions and forces (n,) of both partners, one after the other. The solid's own
    drives and its solution belong to the first."""

    def __init__(self, face, *solid):
        self.face = face
        super().__init__(*solid)
        self.matrices = face.matrices(self.entities, self.dofs.order)
        self.partners = count = face.partners
        if count == 1:
            return
        from scipy.sparse import block_diag

        def both(matrix):
            return None if matrix is None else block_diag([matrix] * count, format='csr')
        self.stiffness, self.mass, self.loss = both(self.stiffness), both(self.mass), both(self.loss)
        self.load, self.held = self._at(0, self.load), self._at(0, self.held)
        self.holds = np.tile(self.holds, count)
        self.basis, self.given = np.kron(np.eye(count), self.basis), np.zeros((len(self.load), 0))
        self.n_modes *= count

    @property
    def travelling(self) -> bool:
        return False

    def _at(self, partner, values) -> np.ndarray:
        """Values (n,) of one partner, 0 of the other."""
        result = np.zeros((self.partners, len(values)), dtype=values.dtype)
        result[partner] = values
        return result.reshape(-1)

    def own(self, values) -> np.ndarray:
        return values.reshape(self.partners, -1)[0]

    def correction(self, force) -> np.ndarray:
        return np.concatenate([DrivenSolid.correction(self, part) for part in np.split(force, self.partners)])

    def on_film(self, vectors) -> tuple:
        parts = [matrix @ self._profiles(part).reshape(matrix.shape[1], -1)
                 for matrix, part in zip(self.matrices, np.split(vectors, self.partners))]
        space = self.face.space
        return np.asarray(space.dof_entities), sum(parts).reshape(space.n_dofs, 3, -1), space.order, None

    def trace(self, space) -> list:
        return self.matrices

    def nodal(self, trace, force) -> np.ndarray:
        result = np.zeros((self.partners, self.dofs.n_dofs, self.components), dtype=np.complex128)
        for own, matrix in zip(result, trace):
            own[self.used] = (matrix.T @ force.reshape(-1)).reshape(-1, 3)[:, :self.components]
        return result.reshape(-1)

    def mean(self, where, direction, label) -> np.ndarray:
        return self._at(direction, super().mean(where, 0, label))

    def shift(self, direction, label) -> np.ndarray:
        return self._at(direction, super().shift(0, label))
