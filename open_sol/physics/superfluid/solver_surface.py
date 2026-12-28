"""SurfaceFilmPhysics: the superfluid film on the free faces of solids in a 3D model on a tetrahedron mesh, its point reads
and its surface triangles for exports and animations. Host numpy, scipy inside functions."""
# The film is a set of mesh faces, no element belongs to it. The fields shown in cuts through the model are those of the
# elements on both sides of each film face (one value per element, the mean of the faces it touches), 0 elsewhere; values
# on the film itself come from the surface features (surface_geometry).
# A face of the solid carries film where the other side is neither solid nor another object that is solid and uncoated nor
# the absorbing shell of an optical model. A selected object that another material makes empty (a hole painted as vacuum)
# is empty there. Faces on the window sides have no vacuum beside them: a film that reaches one ends there with no flux.
# Mirror planes of the model (core.mirror) are such window sides, and no flux with d eta / dn = 0 is the even wave: the
# drawn film is 1 / mirror_factor of the whole one, whose waves have the same frequency and mirror_factor x the effective
# mass of the drawn part. Odd waves are not found. Tables of the film at rest are of the drawn part.
# Objects full of helium (add_filled, not part of the solid) carry no film on their walls; their free faces are liquid surfaces
# and belong to the film whatever the film features coat (space.free_surface). A mirror plane cuts them like the film.
# The weak forms are those of a flat film on the bent surface (space_surface header); the curvature energy of the liquid
# surface is in the film law (laws.SurfaceLaw, setting wall_curvature): a sphere of radius R gives sigma (l - 1) (l + 2) / R^2,
# sigma l (l + 1) / R^2 without it. Flat mesh faces have no curvature: _check_facets then compares hollow walls with the
# limit of a long hole.
import io
import math
from itertools import chain

import numpy as np

from ...core.backend import to_host
from ...core.model_check import model_check_of
from ...fem.object_surfaces import OFF_DRAWING, STAIRCASE_REMEDY, share_off_drawing
from ...fem.renderer3d import LagrangeSampleRenderer
from .filling import FACET_BEND, cole_saam_limit, faceted_bends, place_text
from .laws import WallFills
from .renderer import film_field_infos
from .solver import SuperfluidFilmBase, film_numbers
from .space import exposed_facets, facet_sides
from .space_surface import surface_film_space

UP_DIRECTIONS = ('z', 'y', 'x')            # what gravity points against
_OPPOSITE = -0.5                           # n_i . n_j below which two faces look at each other
_POINT_TOLERANCE = 0.25                    # x the longest edge of a face: a point this far off it still lies on the film
_UNEVEN_GRAVITY = 1e-3                     # height term against alpha / h^3 across a mirror plane


class SurfaceFilmPhysics(SuperfluidFilmBase):
    """Module header. solids: bool per element, objects that are solid (they carry no film unless a film feature selects
    them); empty: bool per element, places a material makes empty; others: (name, bool per element) of materials that say
    nothing about being solid; mirror_axes: axes (0, 1, 2) across a mirror plane of the model, one entry per plane;
    drawn: points (n, 3) -> bool inside, per drawn object (() leaves the surface unchecked). Held data: mesh faces whose
    film points are held."""

    name = 'superfluid_film_3d'
    type_text = '3D superfluid film'
    holds_volumes = True
    space_parts = (*SuperfluidFilmBase.space_parts, '_faces', '_geometry', '_bends')

    def __init__(self, domain, *, up_direction='z', solids=None, empty=None, others=(), mirror_axes=(), drawn=(),
                 **settings):
        if up_direction not in UP_DIRECTIONS:
            raise ValueError(f"3D superfluid film: up_direction must be {', '.join(UP_DIRECTIONS)}, got {up_direction!r}")
        self.up_axis = 'xyz'.index(up_direction)
        self.mirror_axes = tuple(int(axis) for axis in mirror_axes)
        self.mirror_factor = float(2 ** len(self.mirror_axes))
        self._facings = {}                 # film feature -> (unit direction, smallest cosine) or None: every face
        self._uncoated = [] if solids is None else [np.asarray(to_host(solids), dtype=bool)]
        self._empty = None if empty is None else np.asarray(to_host(empty), dtype=bool)
        self._others = tuple(others)
        self._drawn = tuple(drawn)
        self._faces = self._geometry = self._bends = self._element_map = None
        super().__init__(domain, **settings)

    def prepare(self, domain) -> None:
        super().prepare(domain)
        self.mesh = domain.mesh

    def finalize(self) -> None:
        """Vortices and traps that this film cannot have are refused here: before the light is solved, not after."""
        fresh = self.static_space is None
        super().finalize()
        if fresh and self.vortices is not None:
            self.vortices._place()
        if fresh and self.vortex_traps is not None:
            self.vortex_traps.check_film()

    # ---- registration ----
    def add_region(self, name, mask, alpha=None, direction=None, angle=None) -> None:
        """Solid (bool per element) whose free faces carry the film; direction (3,): only faces whose outward normal lies
        within `angle` [deg] of it."""
        mask = self._window_values(mask).astype(bool)
        if self._empty is not None:
            mask = mask & ~self._empty
        if not mask.any():
            raise ValueError(f"{self.label}: '{name}' selects no solid element (its objects lie outside the drawing or "
                             'hold vacuum, air or helium)')
        alpha = self._alpha_values(alpha)
        for other, region, other_alpha in self._regions:
            shared = region & mask
            if shared.any() and (np.broadcast_to(other_alpha, shared.shape)[shared]
                                 != np.broadcast_to(alpha, shared.shape)[shared]).any():
                raise ValueError(f"{self.label}: '{other}' and '{name}' coat the same object with different van der "
                                 'Waals coefficients; the coefficient belongs to the solid: give both the same')
        facing = None
        if direction is not None:
            direction = np.asarray(direction, dtype=np.float64)
            length = float(np.linalg.norm(direction))
            if direction.shape != (3,) or not (math.isfinite(length) and length > 0.0):
                raise ValueError(f"{self.label}: '{name}' needs a direction that is not (0, 0, 0)")
            if angle is None or not 0.0 < angle <= 180.0:
                raise ValueError(f"{self.label}: '{name}' needs an angle between 0 and 180 degrees, got {angle!r}")
            facing = (direction / length, math.cos(math.radians(angle)) - 1e-9)
        super().add_region(name, mask, alpha)
        self._facings[name] = facing

    def add_uncoated(self, mask) -> None:
        """Solid that carries no film: faces against it are not free (bool per element)."""
        self._check_open('uncoated solid')
        mask = self._window_values(mask).astype(bool)
        self._uncoated.append(mask if self._empty is None else mask & ~self._empty)

    # ---- which faces ----
    @property
    def n_grid_elements(self) -> int:
        return self.mesh.n_elements

    def _bodies(self) -> tuple:
        """(coated solid, full of helium or None), bool per element inside the window."""
        window = np.asarray(self.mesh.window_elements(), dtype=bool)
        return self.region_mask & window, self._filled_elements(window, self._uncoated)

    def _bulk_potential(self, elements):
        from .volume import BulkPotential
        return BulkPotential(self.mesh, elements, self.order)

    def film_faces(self) -> np.ndarray:
        """Int64 mesh faces that carry the film, ascending, free surfaces of filled volumes included."""
        if self._faces is not None:
            return self._faces
        mesh, (solid, filled) = self.mesh, self._bodies()
        body = solid if filled is None else solid | filled
        covered = ~np.asarray(mesh.window_elements(), dtype=bool)
        for mask in self._uncoated:
            covered = covered | mask
        faces = exposed_facets(mesh.face_elements, body, covered)
        inner, _ = facet_sides(mesh.face_elements, faces, body)
        mouths = np.zeros(len(faces), dtype=bool) if filled is None else filled[inner]
        if mouths.all():
            raise ValueError(f'{self.label}: the objects of the film features have no free face inside the model: each is '
                             'covered by another solid or fills the whole space')
        corners = mesh.points[mesh.faces[faces]]                                                 # (k, 3, 3)
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        outward = np.einsum('kc,kc->k', normals, corners[:, 0] - mesh.centroids(inner))
        normals *= (np.where(outward > 0.0, 1.0, -1.0) / np.linalg.norm(normals, axis=1))[:, None]
        coated = np.zeros(len(faces), dtype=bool)
        for name, mask, _ in self._regions:
            facing, own = self._facings[name], mask[inner] & ~mouths
            if facing is not None:
                own = own & (normals @ facing[0] >= facing[1])
            if not own.any():
                raise ValueError(f"{self.label}: no free face of the objects of '{name}'"
                                 + ('' if facing is None else ' points into the chosen direction')
                                 + ': the feature coats nothing')
            coated |= own
        self._faces = faces[coated | mouths]
        return self._faces

    def _new_space(self, azimuthal_order):
        solid, filled = self._bodies()
        return surface_film_space(self.mesh, self.film_faces(), solid, order=self.order, filled_elements=filled)

    def _film_ready(self) -> None:
        space, mesh = self.static_space, self.mesh
        corners = mesh.points[mesh.faces[space.element_entities]]                                # (m, 3, 3)
        sides = corners - np.roll(corners, 1, axis=1)
        self.element_sizes = np.sqrt((sides ** 2).sum(axis=-1)).max(axis=1)
        self.display = (np.concatenate([space.parent_elements, space.outer_elements]),
                        np.tile(np.arange(space.n_elements), 2))

    def _check_drawing(self) -> None:
        """Refuses a film on a mesh that cuts the drawn surface into steps."""
        if not self._drawn:
            return
        share, area = share_off_drawing(self.mesh, self.film_faces(), self._drawn)
        if share > OFF_DRAWING:
            model_check_of(self.domain).refuse(
                f'{self.label}: {100.0 * share:.0f} % of the coated surface on the mesh lies off the drawn one: '
                f'its area ({area:.4g} m^2) and the frequencies of the waves on it are wrong. {STAIRCASE_REMEDY}',
                'area, mass and frequencies can be wrong by tens of per cent')

    def _film_notes(self) -> None:
        self._check_drawing()
        space = self.static_space
        for name, mask in self._others:
            touching = int(np.asarray(to_host(mask), dtype=bool)[space.outer_elements].sum())
            if touching:
                self.finalize_warnings.append(
                    f"{touching} film faces border the material '{name}', which has no solid data and is taken as empty "
                    'space: if it is a solid, select its objects in an uncoated_solid feature')
        parts = space.n_components
        text = (f"{space.n_elements:,} mesh faces carry the film ({parts} connected part{'s' if parts > 1 else ''}, area "
                f'{space.area:.4g} m^2, elements up to {self.element_sizes.max():.3g} m)')
        if self.mirror_axes:
            text += (f': 1 / {self.mirror_factor:g} of the whole film. Only waves that are even about the mirror planes are '
                     'found; effective masses are of the whole film, areas and volumes of the drawn part')
        self.finalize_notes.append(text)

    def _held_dofs(self, space) -> np.ndarray:
        from ...fem.dofs3d import face_entities
        held = np.zeros(space.n_dofs, dtype=bool)
        for name, faces in self._held:
            found = np.isin(space.dof_entities, face_entities(self.mesh, 2, np.asarray(faces, dtype=np.int64)))
            if not found.any():
                raise ValueError(f"{self.label}: held_edge '{name}' does not touch the film")
            held |= found
        if held.all():
            raise ValueError(f'{self.label}: the held_edge features hold the whole film: select the side of the model or '
                             'the uncoated object where the film ends, not the coated object')
        return held

    def _height(self, points):
        return points[..., self.up_axis]

    # ---- checks of the film at rest ----
    def _static_checks(self, profile) -> None:
        super()._static_checks(profile)
        for _, error in self._closed_walls(profile, self._rest_potential):
            raise error
        self._check_facets(profile)
        if self.gravity and self.up_axis in self.mirror_axes:
            heights = self._height(self.static_space.points)
            pull = float(self.law.alpha[self.film_elements].min()) / profile.maximum ** 3
            if self.gravity * float(np.ptp(heights)) > _UNEVEN_GRAVITY * pull:
                self.warn_once('mirror gravity', 'a mirror plane lies across the up direction, but the weight of the film '
                                                 'makes it thicker below than above: the two halves are not alike. Set '
                                                 'gravity to 0 or draw the whole object')

    def _wall_bends(self):
        if self.mesh.curved:
            return super()._wall_bends()
        if self._bends is None:
            self._bends = faceted_bends(self.static_space)
        labels, bends = self._bends
        return np.abs(bends)[labels]

    def _closed_walls(self, profile, potential):
        yield from self._closed_gaps(profile)
        yield from self._closed_facets(profile, potential)

    def _closed_gaps(self, profile):
        """_closed_walls where the films of two faces that look at each other would meet and fill the gap."""
        from scipy.spatial import cKDTree
        space, mesh, coated = self.static_space, self.mesh, self.film_elements
        middles = mesh.points[mesh.faces[space.element_entities[coated]]].mean(axis=1)
        normals = space.normals[coated].mean(axis=1)                         # of a curved face a little below length 1
        lengths = self.element_sizes[coated]
        thickness = space.element_means(profile.thickness)[coated]
        numbers = film_numbers(coated, space.n_elements)
        for axis in set(self.mirror_axes):                  # half a gap is drawn: the other film is the mirror image
            facing = np.abs(normals[:, axis]) > 0.5
            plane = np.array(mesh.window)[np.where(normals[:, axis] > 0.0, axis + 3, axis)]
            left = np.where(facing, np.abs(plane - middles[:, axis]), np.inf)
            closed = thickness >= left
            if closed.any():
                worst = int(np.argmin(left - thickness))
                yield numbers[closed], ValueError(
                    f'{self.label}: a gap of {2.0 * left[worst]:.3g} m across the mirror plane is filled by the '
                    f'film ({thickness[worst]:.3g} m thick) and its image: {_FILL_IT}')
        # a pair is found from its longer face: |apart|^2 <= gap^2 + aside^2 with aside below that length
        near = cKDTree(middles).query_ball_point(middles, 2.0 * profile.maximum + lengths, workers=-1)
        counts = np.fromiter((len(entry) for entry in near), dtype=np.int64, count=len(near))
        first = np.repeat(np.arange(len(near)), counts)
        second = np.fromiter(chain.from_iterable(near), dtype=np.int64, count=int(counts.sum()))
        chosen = lengths[second] <= lengths[first]
        first, second = first[chosen], second[chosen]
        opposite = np.einsum('kc,kc->k', normals[first], normals[second]) < _OPPOSITE
        first, second = first[opposite], second[opposite]
        if not first.size:
            return
        apart = middles[second] - middles[first]
        gap = np.einsum('kc,kc->k', apart, normals[first])
        aside = np.linalg.norm(apart - gap[:, None] * normals[first], axis=1)
        closed = ((gap > 0.0) & (aside < 0.5 * (lengths[first] + lengths[second]))
                  & (thickness[first] + thickness[second] >= gap))
        if closed.any():
            worst = int(np.argmin(np.where(closed, gap, np.inf)))
            x, y, z = middles[first[worst]]
            yield numbers[np.concatenate([first[closed], second[closed]])], ValueError(
                f'{self.label}: a gap of {gap[worst]:.3g} m near (x, y, z) = ({x:.6g}, {y:.6g}, {z:.6g}) m is '
                f'filled by the films of its two sides ({thickness[first[worst]]:.3g} and '
                f'{thickness[second[worst]]:.3g} m thick): {_FILL_IT}')

    def _facet_patches(self, profile, potential):
        """Round walls drawn with flat mesh faces, where the law sees no curvature: (patch of each film element, bend [1/m]
        and mu [m^2/s^2] of each patch, its first film element); None without a curvature energy or on curved faces."""
        if not self.wall_curvature or not self.helium.surface_tension > 0.0 or self.mesh.curved:
            return None
        space = self.static_space
        if self._bends is None:
            self._bends = faceted_bends(space)
        labels, bends = self._bends
        areas = np.bincount(labels, weights=space.element_areas)
        pull = profile.chemical_potential[space.component_of_element] - space.element_average(potential)
        pull = np.bincount(labels, weights=space.element_areas * pull) / areas
        first = np.unique(labels, return_index=True)[1]
        return labels, np.where(space.free_surface[first], 0.0, bends), pull, first

    def _closed_facets(self, profile, potential):
        """_closed_walls (WallFills) where a long hole with the bend of a wall of flat faces would be full
        (filling.cole_saam_limit)."""
        patches = self._facet_patches(profile, potential)
        if patches is None:
            return
        labels, bends, pull, first = patches
        space, sigma, density = self.static_space, self.helium.surface_tension, self.helium.density
        hollow = np.flatnonzero(bends > 0.0)
        if hollow.size:
            alpha = self.law.alpha[first[hollow], 0]
            beyond = pull[hollow] - cole_saam_limit(1.0 / bends[hollow], alpha, sigma, density)[1]
            worst = int(np.argmax(beyond))
            if beyond[worst] > 0.0:
                patch = hollow[worst]
                place = place_text(space.points[labels == patch].reshape(-1, 3).mean(axis=0))
                yield np.flatnonzero(np.isin(labels, hollow[beyond > 0.0])), WallFills(
                    f'{self.label}: the round wall around {place} (radius {1.0 / bends[patch]:.3g} m, drawn with flat mesh '
                    'faces) holds no film in a long hole at this amount of helium '
                    f'({self.flat_film(first[patch], pull[patch]):.3g} m on flat faces): it fills. A hole shorter than about '
                    f'three radii can stay open, which this mesh cannot decide. {_ROUND_WALLS}; or draw the helium in the hole '
                    'as an object flush with the faces around it and select it in a filled_volume feature')

    def _check_facets(self, profile) -> None:
        """A warning where round walls of flat faces miss a bend that counts."""
        patches = self._facet_patches(profile, self._rest_potential)
        if patches is None:
            return
        _, bends, pull, _ = patches
        sigma, density = self.helium.surface_tension, self.helium.density
        share = np.abs(bends) * sigma / density / np.maximum(np.abs(pull), 1e-300)
        worst = int(np.argmax(share))
        if share[worst] > FACET_BEND:
            self.warn_once('facets', f'round walls are drawn with flat mesh faces, so the film does not feel their curvature '
                                     f'(radius {1.0 / abs(bends[worst]):.3g} m: {share[worst]:.2g} x the attraction of the wall '
                                     f'at this film). {_ROUND_WALLS} to silence this')

    # ---- reads on the surface ----
    def film_point(self, position, what):
        """(dofs (n,), weights (n,)) that read a film field at the film point nearest to a position (3,) [m], found again when
        a hole filled or emptied since; ValueError for one that does not lie on the film."""
        return _FilmPoint(self, position, what)

    def _nearest_point(self, position, what) -> tuple:
        space, mesh = self.static_space, self.mesh
        corners = mesh.points[mesh.faces[space.element_entities]]
        distance, barycentric = _nearest_on_triangles(np.asarray(position, dtype=np.float64), corners)
        nearest = int(np.argmin(distance))
        if distance[nearest] > _POINT_TOLERANCE * self.element_sizes[nearest]:
            raise ValueError(f'{self.label}: {what} does not lie on the film: the nearest coated face is '
                             f'{distance[nearest]:.3g} m away. Put the point on the surface of the coated object')
        matrix = space.sampling_matrix(space.element_entities[[nearest]], barycentric[[nearest]])
        return matrix.indices, matrix.data

    def surface_geometry(self) -> dict:
        """The film, free surfaces of filled volumes included (as flat faces: their height is the thickness there), as flat
        triangles between its dofs (a quadratic face in 4): points (n, 3) [m], triangles (k, 3) int32
        counter-clockwise seen from outside, normals (n, 3) out of the solid (area mean; 0 where the sides of a sharp
        edge cancel), areas (n,) [m^2] around each point."""
        if self._geometry is None:
            space = self.static_space
            local, points = space.element_dofs, space.dof_points
            corners = points[local[:, :3]]
            turn = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            flip = np.einsum('mc,mc->m', turn, space.normals.mean(axis=1)) < 0.0
            a, b, c = local[:, 0], np.where(flip, local[:, 2], local[:, 1]), np.where(flip, local[:, 1], local[:, 2])
            if self.order == 1:
                triangles = np.stack([a, b, c], axis=1)
            else:                                                            # local 3, 4, 5: the edges ab, ac, bc
                ab, ca = np.where(flip, local[:, 4], local[:, 3]), np.where(flip, local[:, 3], local[:, 4])
                bc = local[:, 5]
                triangles = np.concatenate([np.stack(entry, axis=1) for entry in (
                    (a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
            corners = points[triangles]
            vectors = 0.5 * np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            nodes, count = triangles.ravel(), len(points)
            areas = np.bincount(nodes, np.repeat(np.linalg.norm(vectors, axis=1), 3), minlength=count) / 3.0
            normals = np.stack([np.bincount(nodes, np.repeat(vectors[:, axis], 3), minlength=count) / 3.0
                                for axis in range(3)], axis=1)
            length = np.linalg.norm(normals, axis=1)
            sound = length > 1e-9 * areas
            normals[sound] /= length[sound, None]
            normals[~sound] = 0.0
            self._geometry = {'points': points, 'triangles': triangles.astype(np.int32), 'normals': normals,
                              'areas': areas}
        return self._geometry

    # ---- fields ----
    def _elements(self):
        """P0 DofMap3D of the element fields."""
        if self._element_map is None:
            from ...fem.dofs3d import lagrange_dofs_3d
            self._element_map = lagrange_dofs_3d(self.mesh, 0)
        return self._element_map

    def field_dofs(self, name):
        """P0 DofMap3D of the state arrays (the transfer contract)."""
        if name not in self.fields:
            raise ValueError(f"{self.label} has no element field '{name}'")
        return self._elements()

    def renderer(self):
        return LagrangeSampleRenderer(self, self.name, film_field_infos(('x', 'y', 'z'), *self.field_labels),
                                      self.shown_label)

    def lagrange_field(self, component) -> tuple:
        """(DofMap3D, host coefficients): one value per element beside the film, 0 elsewhere."""
        return self._elements(), self.grid_field(component)


_ROUND_WALLS = ('Set geometry_order 2 in the mesh (gmsh or swept layers), whose round walls are curved, or switch '
                'wall_curvature off')
_FILL_IT = ('it fills. Draw the helium in it as an object flush with the faces around the gap and select it in a filled_volume '
            'feature, coat other faces, or take less helium')


class _FilmPoint:
    """film_point: unpacks to (dofs, weights) of the present film space."""

    def __init__(self, solver, position, what):
        self._given = solver, position, what
        self._space, self._row = solver.static_space, solver._nearest_point(position, what)

    def __iter__(self):
        solver, position, what = self._given
        if solver.static_space is not self._space:
            self._space, self._row = solver.static_space, solver._nearest_point(position, what)
        return iter(self._row)


def _nearest_on_triangles(point, corners) -> tuple:
    """(distances (m,), barycentrics (m, 3)) of the points of triangles (m, 3, 3) nearest to a point (3,)."""
    first, second = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    away = point - corners[:, 0]
    g11, g12, g22 = (np.einsum('mc,mc->m', a, b) for a, b in ((first, first), (first, second), (second, second)))
    p1, p2 = np.einsum('mc,mc->m', first, away), np.einsum('mc,mc->m', second, away)
    determinant = g11 * g22 - g12 ** 2
    u, v = (g22 * p1 - g12 * p2) / determinant, (g11 * p2 - g12 * p1) / determinant
    barycentric = np.stack([1.0 - u - v, u, v], axis=1)
    inside = (barycentric >= 0.0).all(axis=1)
    distance = np.where(inside, np.linalg.norm(away - u[:, None] * first - v[:, None] * second, axis=1), np.inf)
    for start, end in ((0, 1), (0, 2), (1, 2)):
        side = corners[:, end] - corners[:, start]
        along = np.clip(np.einsum('mc,mc->m', point - corners[:, start], side) / np.einsum('mc,mc->m', side, side),
                        0.0, 1.0)
        reach = np.linalg.norm(point - corners[:, start] - along[:, None] * side, axis=1)
        nearer = reach < distance
        distance[nearer] = reach[nearer]
        barycentric[nearer] = 0.0
        barycentric[nearer, start], barycentric[nearer, end] = 1.0 - along[nearer], along[nearer]
    return distance, barycentric


def vtk_surface_text(title, points, triangles, scalars, vectors=None) -> str:
    """Legacy ASCII VTK file (PolyData) of a triangle surface: scalars {name: (n,)}, vectors {name: (n, 3)}, names
    without blanks."""
    count = len(points)
    stream = io.StringIO()
    stream.write(f'# vtk DataFile Version 3.0\n{" ".join(str(title).split())[:200]}\nASCII\nDATASET POLYDATA\n'
                 f'POINTS {count} double\n')
    np.savetxt(stream, points, fmt='%.10g')
    stream.write(f'POLYGONS {len(triangles)} {4 * len(triangles)}\n')
    np.savetxt(stream, np.column_stack([np.full(len(triangles), 3), triangles]), fmt='%d')
    stream.write(f'POINT_DATA {count}\n')
    for name, values in scalars.items():
        stream.write(f'SCALARS {name} double 1\nLOOKUP_TABLE default\n')
        np.savetxt(stream, np.asarray(values, dtype=np.float64), fmt='%.10g')
    for name, values in (vectors or {}).items():
        stream.write(f'VECTORS {name} double\n')
        np.savetxt(stream, np.asarray(values, dtype=np.float64), fmt='%.10g')
    return stream.getvalue()
